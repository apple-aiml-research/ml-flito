#
# For licensing see accompanying LICENSE file.
# Copyright (C) 2026 Apple Inc. All Rights Reserved.
#
# The file implements the pytorch lightning module (trainer) for
# learning a generative model of shape tokens.

import bisect
import contextlib
import copy
import functools
import gc
import math
import os
import pathlib
import pprint
import shutil
import tempfile
import typing as T
import warnings

try:
    import mlx.core as mx

    HAS_MLX = True
except ImportError:
    mx = None
    HAS_MLX = False


import numpy as np
import PIL.Image

import torch
import torch.distributed as dist
import torch.nn.functional as F
import torch.utils.checkpoint
from torch.utils.data._utils.collate import default_collate

from lito.flow import imeanflow, path
from lito.models import dit, dit_imf

try:
    from lito.models import intrinsic_predictor
except:
    intrinsic_predictor = None
from lito.models.dino import SpatialDinov2
from lito.models.ema import ModelEmaV2
from lito.odelibs import ode_solvers
from lito.script_utils import cache_dirs, config_utils, pl_utils
from lito.trainers import base as base_trainer, lito_trainer
from plibs import ppoint, rigid_motion, structures, utils

if T.TYPE_CHECKING:  # annotations only; importing it needs the `tensorboard` package
    from torch.utils.tensorboard import SummaryWriter


def convert_1head_to_multihead_state_dict(
    src_state_dict: dict,
    target_model: torch.nn.Module,
) -> dict:
    """Convert a single-head velocity estimator checkpoint to multi-head.

    Splits the tail of ``shared_blocks`` into per-head ``modality_blocks`` and
    duplicates ``modality_final_layers.0`` for each head.  Handles the
    ``velocity_estimator``, ``velocity_estimator_ema``, and
    ``velocity_estimator_ema_target`` prefixes.

    Returns the state dict unchanged when conversion is not needed (source
    already matches target layout).

    Example mapping (src shared=28, tgt shared=20, modality_blocks=8, heads=2):
        shared_blocks.{0..19}          -> shared_blocks.{0..19}         (keep)
        shared_blocks.{20..27}         -> modality_blocks.0.{0..7}      (split)
        shared_blocks.{20..27}         -> modality_blocks.1.{0..7}      (split)
        modality_final_layers.0        -> modality_final_layers.0       (keep)
        modality_final_layers.0        -> modality_final_layers.1       (duplicate)

    Both heads start identical so the model behaves like the 1-head version at step 0.

    Args:
        src_state_dict: Checkpoint state dict (Lightning ``state_dict`` key).
        target_model: The newly constructed model to load into.
    """
    if not hasattr(target_model, "velocity_estimator"):
        return src_state_dict

    tgt_ve = target_model.velocity_estimator
    tgt_num_shared = len(tgt_ve.shared_blocks)
    tgt_num_modalities = tgt_ve.num_modalities
    tgt_num_mod_blocks = len(tgt_ve.modality_blocks[0]) if tgt_num_modalities > 0 else 0

    # nothing to convert if target is single-head or has no modality blocks
    if tgt_num_modalities <= 1 or tgt_num_mod_blocks == 0:
        return src_state_dict

    # count how many shared blocks the source checkpoint has
    src_num_shared = (
        max(
            (int(k.split(".")[2]) for k in src_state_dict if k.startswith("velocity_estimator.shared_blocks.")),
            default=-1,
        )
        + 1
    )

    # source has fewer/equal shared blocks — no tail to split
    if src_num_shared <= tgt_num_shared:
        return src_state_dict

    print(
        f"[1head->multihead] Converting: src shared_blocks={src_num_shared} -> "
        f"tgt shared_blocks={tgt_num_shared} + modality_blocks={tgt_num_mod_blocks} x {tgt_num_modalities} heads"
    )

    # all three module copies that mirror the velocity_estimator weights
    prefixes = [
        "velocity_estimator.",
        "velocity_estimator_ema.module.",
        "velocity_estimator_ema_target.module.",
    ]

    new_state_dict = {}
    for key, val in src_state_dict.items():
        remapped = False
        # each key matches at most one prefix (they are non-overlapping)
        for prefix in prefixes:
            if not key.startswith(prefix):
                continue

            suffix = key[len(prefix) :]  # e.g. "shared_blocks.20.norm1.weight"

            if suffix.startswith("shared_blocks."):
                parts = suffix.split(".", 2)  # ["shared_blocks", "20", "norm1.weight"]
                block_idx = int(parts[1])
                rest = parts[2]

                if block_idx < tgt_num_shared:
                    # within the new shared range — keep as-is
                    new_state_dict[key] = val
                else:
                    # past the new shared range — duplicate into each head's modality blocks
                    mod_idx = block_idx - tgt_num_shared
                    for head in range(tgt_num_modalities):
                        new_key = f"{prefix}modality_blocks.{head}.{mod_idx}.{rest}"
                        new_state_dict[new_key] = val.clone()
                        print(f"  {key} -> {new_key}")
                remapped = True

            elif suffix.startswith("modality_final_layers.0."):
                # duplicate the single final layer to all heads
                rest = suffix[len("modality_final_layers.0.") :]
                for head in range(tgt_num_modalities):
                    new_key = f"{prefix}modality_final_layers.{head}.{rest}"
                    new_state_dict[new_key] = val.clone()
                    if head > 0:
                        print(f"  {key} -> {new_key}")
                remapped = True

            if remapped:
                break

        if not remapped:
            new_state_dict[key] = val

    return new_state_dict


# Modules whose tensors may be zero-padded by `pad_cond_dim_state_dict`. A prefix rather than
# an exact parameter path so this does not encode which layer of `cond_embedder` is an Mlp.
_COND_DIM_PAD_PREFIXES: T.Tuple[str, ...] = ("cond_embedder.", "patch_encoder.")


def pad_cond_dim_state_dict(
    src_state_dict: dict,
    target_model: torch.nn.Module,
) -> dict:
    """Zero-pad a checkpoint's conditioning tensors so it loads into a camera-conditioned model.

    Enabling `cond_use_patch_origin` / `cond_use_patch_plucker` / `cond_use_pixel_plucker`
    widens `dim_cond_token` (and, for pixel plucker, the conv's `in_channels`), changing tensor
    SHAPES. `load_state_dict(strict=False)` does not tolerate that -- `strict` governs only
    missing/unexpected KEYS, while a size mismatch is always a hard error.

    The appended channels are a suffix (dino | conv | ray_origin 3 | plucker 6 for tokens,
    rgb 3 | alpha 1 | plucker 6 for conv inputs -- see `SpatialDinov2.get_learnable_model`), so
    zero-padding them leaves the model numerically identical to the source checkpoint at step 0.

    Args:
        src_state_dict:
            Checkpoint state dict (Lightning's `state_dict` entry).
        target_model:
            The freshly constructed Lightning module to load into.

    Returns:
        A new state dict, affected tensors zero-padded. A no-op when shapes already match.

    Raises:
        RuntimeError: a shape differs in a way camera conditioning cannot explain -- outside the
            padded modules, more than one dim changed, or the checkpoint is WIDER than the model.
    """
    tgt_state_dict = target_model.state_dict()

    new_state_dict = {}
    num_padded = 0
    for key, val in src_state_dict.items():
        tgt = tgt_state_dict.get(key, None)
        if tgt is None or not isinstance(val, torch.Tensor) or val.shape == tgt.shape:
            # Unexpected keys are left for load_state_dict(strict=False) to report.
            new_state_dict[key] = val
            continue

        grown = [i for i in range(val.ndim) if val.shape[i] != tgt.shape[i]] if val.ndim == tgt.ndim else []
        if (
            not any(prefix in key for prefix in _COND_DIM_PAD_PREFIXES)
            or len(grown) != 1
            or tgt.shape[grown[0]] < val.shape[grown[0]]
        ):
            raise RuntimeError(
                f"[pad_cond_dim] {key}: cannot pad checkpoint shape {tuple(val.shape)} to model shape "
                f"{tuple(tgt.shape)}. Camera conditioning only ever grows ONE dim of a "
                f"{'/'.join(_COND_DIM_PAD_PREFIXES)} tensor, so some other config value changed."
            )

        pad_dim = grown[0]
        padded = torch.zeros(tgt.shape, dtype=val.dtype, device=val.device)
        # Copy into the LEADING slice, leaving the appended channels at zero.
        padded.narrow(dim=pad_dim, start=0, length=val.shape[pad_dim]).copy_(val)
        new_state_dict[key] = padded
        num_padded += 1
        print(f"[pad_cond_dim] {key}: {tuple(val.shape)} -> {tuple(tgt.shape)} (zero-padded on dim {pad_dim})")

    if num_padded == 0:
        print("[pad_cond_dim] nothing to pad -- checkpoint conditioning dims already match the model")
    return new_state_dict


class _ODEFuncModule(torch.nn.Module):
    """ODE dynamics for the e2e sampler: ``dx/dt = velocity(t, x | cond)``.

    Wraps the trainer's grad-enabled velocity estimator so that (a) it can be
    handed to ``torchdiffeq.odeint_adjoint`` (which requires an ``nn.Module``)
    and (b) it can be reused as the plain callable for the ``unrolled`` /
    ``per_step_grad_ckpt`` paths, so every backprop strategy integrates the
    exact same dynamics.

    ``odeint_adjoint`` is a custom autograd ``Function``; ambient autocast does
    not reliably cross its forward/backward boundary (the backward re-solves the
    ODE and re-evaluates the network). We therefore (a) run the ODE accumulation
    in fp32 by casting the state to fp32 on entry and the velocity back to fp32
    on exit, and (b) self-manage autocast here (flags captured at call time,
    where Lightning has autocast active) so the SAME precision runs in the
    forward solve and the adjoint backward re-solve.

    ``velocity_fn`` is stored as a bound method (a plain attribute, NOT an
    ``nn.Module`` child), so ``self.parameters()`` stays empty and the caller
    MUST pass ``adjoint_params`` explicitly (velocity_estimator params +
    cond_tokens) for the adjoint path.
    """

    def __init__(
        self,
        velocity_fn: T.Callable,  # bound trainer._e2e_estimate_velocity
        cond_tokens: torch.Tensor,  # (b, nc, d)
        cfg_scale: float,
        autocast_enabled: bool,
        autocast_dtype: torch.dtype,
        ffn_use_grad_checkpointing: T.Union[bool, int] = False,
    ):
        super().__init__()
        self._velocity_fn = velocity_fn
        self.cond_tokens = cond_tokens  # plain attribute (not registered as buffer/param)
        self.cfg_scale = cfg_scale
        self._autocast_enabled = autocast_enabled
        self._autocast_dtype = autocast_dtype
        self._ffn_use_grad_checkpointing = ffn_use_grad_checkpointing

    def forward(
        self,
        t: torch.Tensor,  # (,) scalar (torchdiffeq convention)
        x: torch.Tensor,  # (b, nl, dl)
        grad_weight: float = 1.0,
    ) -> torch.Tensor:
        """Return the velocity at (t, x), in fp32.

        Args:
            t:
                (,), scalar time (broadcast to (b,) internally).
            x:
                (b, nl, dl), current latent state.
            grad_weight:
                PER-STEP GRADIENT WEIGHT for the CONDITIONING. ``cond_tokens`` is an
                activation, not a parameter -- the patch encoder runs once, outside the
                integration loop, and its output is held here as a plain attribute -- so
                ``grad_scaled_parameters`` cannot reach it. Without this the velocity
                estimator would get the per-step learning rate and the image encoder would
                not, and this recipe trains both. Defaults to 1.0 so ``odeint_adjoint``'s
                two-argument ``func(t, x)`` call is unchanged.

        Returns:
            (b, nl, dl), velocity in fp32.
        """
        b = x.shape[0]
        x = x.float()  # (b, nl, dl), run the ODE accumulation in fp32
        t = t.reshape(1).expand(b)  # (b,)
        # Value-identical (grad_scale is a forward identity); only the gradient reaching the
        # patch encoder from THIS step is scaled.
        cond_tokens = grad_scale(self.cond_tokens, grad_weight)  # (b, nc, d)
        with torch.autocast(
            device_type=x.device.type,
            dtype=self._autocast_dtype,
            enabled=self._autocast_enabled,
        ):
            v = self._velocity_fn(
                t=t,  # (b,)
                x=x,  # (b, nl, dl)
                cond_tokens=cond_tokens,  # (b, nc, d)
                cfg_scale=self.cfg_scale,
                ffn_use_grad_checkpointing=self._ffn_use_grad_checkpointing,
            )  # (b, nl, dl)
        return v.float()  # (b, nl, dl)


def _make_step_grad_probe_hook(
    probe: T.Dict[int, T.Dict[str, T.Any]],
    step_index: int,
) -> T.Callable[[torch.Tensor], None]:
    """Build a backward hook that records ``||dL/dx_k||`` for one integrator step.

    A factory rather than an inline lambda for two reasons, both of which are bugs
    otherwise: a closure defined in a loop captures the loop variable by REFERENCE, so
    every hook would report the last step's index; and the probe is keyed by index rather
    than appended because backward hooks fire in REVERSE topological order, so append
    order is ``N..1`` and any positional reading of it is silently reversed.

    The hook stores a norm TENSOR, never a float. Calling ``.item()`` inside a backward
    hook forces a device sync, and with one hook per integrator step that serializes
    ``num_steps`` stalls into the backward pass. The caller converts after ``backward()``
    returns.

    ``probe[step_index]["t"]`` is written by the SAMPLER at forward time, not here: the
    integrator owns the time grid, and re-deriving it from ``linspace(t_eps, 1, N+1)`` at
    the plotting site would silently lie the day a sampler uses non-uniform steps.

    Args:
        probe: Mutable ``{step index: {"t": float, "norm": (,)}}`` the hook writes into.
        step_index: 1-based index of the state this hook is attached to, so ``x_N`` (the
            final sample, at ``t = 1``) is ``num_steps`` and ``x_1`` is the first step's
            output.

    Returns:
        A hook suitable for ``Tensor.register_hook``.
    """

    def _hook(grad: torch.Tensor):
        """Record this state's incoming gradient norm.

        Args:
            grad: (b, nl, dl), ``dL/dx_{step_index}``.
        """
        probe[step_index]["norm"] = grad.detach().norm()  # (,)

    return _hook


def resolve_backprop_start_step(
    num_steps: int,
    t_eps: float,
    backprop_from_t: T.Optional[float],
) -> int:
    """Index of the first integrator step that carries gradient (DRaFT-K by TIME).

    THE one definition of the truncation boundary. Both differentiable samplers use it to
    decide which steps run under ``no_grad``, and ``_StepContext.rollout`` uses it to REPORT
    how many steps carried gradient -- so the logged number cannot drift from the behavior,
    and a future non-uniform time grid is one edit rather than three.

    A module-level function rather than a method because it needs no model state, only
    ``t_eps``: the samplers are routinely bound onto lightweight test hosts, and making this a
    method meant every such host had to grow an attribute that has nothing to do with what it
    is standing in for. ``LiToDiTTrainer.resolve_backprop_start_step`` is a thin wrapper for
    callers that already hold a generator.

    Parameterized by ``t`` rather than by a step count because the gradient-amplification knee
    sits at a fixed TIME. Measured on the ``singleview_dmd`` recipe,
    ``||dL/dx_t|| / ||dL/dx_1||`` is flat (~1) for ``t >= 0.8``, then grows ~2x per Euler step
    down to ``t ~ 0.35``, then saturates near 400x -- so the useful threshold is a time, and a
    fixed ``K`` steps would straddle it differently for every drawn ``num_steps`` (``K=4``
    covers ``t >= 0.733`` at 15 steps but ``t >= 0.84`` at 25).

    Step ``i`` produces the state at ``ts[i + 1]``, so it carries gradient iff
    ``ts[i + 1] >= backprop_from_t``. Computed from an actual ``linspace`` rather than solved
    in closed form, so it agrees with the sampler's own grid exactly instead of to within a
    float epsilon.

    Args:
        num_steps: Integrator steps this rollout will take.
        t_eps: Start of the sampler's time grid.
        backprop_from_t: Truncation threshold in ``[0, 1)``, or None for full backprop.

    Returns:
        The first step index that carries gradient; ``0`` means full backprop. Always
        ``<= num_steps - 1``, because ``ts[num_steps] == 1.0`` and the spec validates
        ``backprop_from_t < 1`` -- so at least the final step is always differentiable.
    """
    if backprop_from_t is None:
        return 0
    ts = torch.linspace(t_eps, 1.0, num_steps + 1)  # (num_steps + 1,)
    for i in range(num_steps):
        if float(ts[i + 1]) >= float(backprop_from_t):
            return i
    # Unreachable while the spec enforces backprop_from_t < 1: ts[-1] is exactly 1.0.
    raise AssertionError(
        f"backprop_from_t={backprop_from_t} left no differentiable step out of {num_steps}; "
        f"resolve_training_spec must reject values >= 1."
    )


class _GradScale(torch.autograd.Function):
    """Identity in the forward pass, multiply by ``w`` in the backward pass.

    A custom ``Function`` rather than the arithmetic trick ``x * w + x.detach() * (1 - w)``
    for two reasons, both of which matter here:

    * The arithmetic form is NOT bit-identical. ``p * 0.3 + p * 0.7 != p`` in floating point,
      so it would perturb the sampled latent the moment a non-trivial weight is set -- and the
      whole point of a gradient reweighting is that it changes only the gradient.
    * It allocates. ``view_as`` shares storage, so scaling every parameter of a 400M model at
      every one of 20 integrator steps costs view metadata rather than 20 copies of the model.

    ``x.view_as(x)`` is the standard way to return an aliasing output from a ``Function``
    (the same shape is always achievable with the input's own strides, so it never fails).
    """

    @staticmethod
    def forward(ctx, x: torch.Tensor, w: float) -> torch.Tensor:
        """Return ``x`` unchanged, remembering ``w`` for the backward pass.

        Args:
            x: Any shape; the tensor whose gradient path is being scaled.
            w: Scale applied to the gradient, NOT to the value.

        Returns:
            Same shape as ``x``, aliasing its storage.
        """
        ctx.grad_weight = float(w)
        return x.view_as(x)

    @staticmethod
    def backward(ctx, grad_out: torch.Tensor):
        """Scale the incoming gradient.

        Args:
            grad_out: Same shape as the forward input; ``dL/d(output)``.

        Returns:
            ``(dL/dx, None)`` -- the second slot is the non-tensor ``w``.
        """
        w = ctx.grad_weight
        return (grad_out if w == 1.0 else grad_out * w), None


def resolve_view_count_weights(
    train_view_count_weights: T.Optional[T.Sequence[float]],
    num_cond_views: int,
) -> T.List[float]:
    """Resolve the per-``k`` sampling weights for how many conditioning views a step uses.

    Module-level and not inlined in ``__init__`` so the None case is testable without
    constructing a trainer (which needs a tokenizer checkpoint). That gap is not hypothetical:
    the resolution used to read ``list(x) or default``, which evaluates ``list(None)`` FIRST and
    raises ``TypeError``, so the documented None default was unreachable for every config that
    did not pass this explicitly -- while the tests hand-built the expected default list and
    asserted the SAMPLER handled it, never that the constructor produced it.

    Args:
        train_view_count_weights:
            Per-``k`` weights, ``k = 1..len(weights)``, or None / empty for the default.
        num_cond_views: The most views a step may condition on.

    Returns:
        Weights for ``k = 1..len``. None resolves to ``[0]*(n-1) + [1]`` -- always
        ``k = num_cond_views``, reproducing the fixed ``[:, :num_cond_views]`` slice from before
        multi-view conditioning existed. Defaulting to ``[1.0]`` instead would look harmless
        today (every current config sets ``num_cond_views: 1``, where the two agree) but would
        silently retrain a future ``num_cond_views > 1`` config on a single view.

    Raises:
        AssertionError: If the list is longer than ``num_cond_views``, or is not non-negative
            with a positive sum.
    """
    # Falsy rather than `is not None`, so an empty list falls back the way it reads.
    weights = list(train_view_count_weights) if train_view_count_weights else [0.0] * (num_cond_views - 1) + [1.0]
    assert len(weights) <= num_cond_views, (
        f"len(train_view_count_weights)={len(weights)} must be <= num_cond_views={num_cond_views}"
    )
    assert all(w >= 0 for w in weights) and sum(weights) > 0, (
        f"train_view_count_weights must be non-negative with positive sum, got {weights}"
    )
    return weights


def grad_scale(x: torch.Tensor, w: float) -> torch.Tensor:
    """Scale the gradient flowing back through ``x`` by ``w``, leaving its VALUE alone.

    Args:
        x: Any shape.
        w: Gradient scale. ``1.0`` returns ``x`` itself, so the default path adds no node at
            all rather than an identity one.

    Returns:
        Same shape and same values as ``x``.
    """
    return x if float(w) == 1.0 else _GradScale.apply(x, float(w))


@contextlib.contextmanager
def grad_scaled_parameters(module: torch.nn.Module, grad_weight: float):
    """View every trainable parameter of ``module`` through ``grad_scale`` for the duration.

    THE mechanism behind per-step gradient weights. Treating each integrator step as its own
    network ``theta_k`` (all numerically equal to the shared ``theta``), the tied-weight
    gradient is ``sum_k g_k`` with ``g_k = h (dv_k/dtheta)^T a_{k+1}``. Entering this with
    ``grad_weight=w_k`` around step ``k``'s velocity evaluation makes the total
    ``sum_k w_k g_k`` EXACTLY: the parameter path is scaled while the state path -- and
    therefore the adjoint ``a`` that carries gradient to the earlier steps -- is untouched.
    Scaling the velocity instead would damp ``a`` as well and the weights would compound;
    scaling the state would make it a discount factor.

    NO PARAMETER IS COPIED. ``grad_scale`` returns a view over the same storage, so the cost
    is one extra autograd node and one parameter-sized multiply per step in BACKWARD, and
    zero bytes of parameter storage.

    Mechanism: ``nn.Module.__getattr__`` resolves ``self.weight`` out of ``_parameters``, so
    writing a plain Tensor there is what makes the module read the scaled view. This is what
    ``torch.nn.utils.stateless._reparametrize_module`` (and hence ``functional_call``) does;
    it is done by hand because the scaling has to wrap an arbitrary call chain
    (``_e2e_estimate_velocity`` -> ``estimate_velocity`` -> the model) rather than one
    ``module(...)`` call.

    MUST BE ENTERED INSIDE THE CHECKPOINTED CALLABLE. With ``use_reentrant=False`` the real
    autograd graph -- including the edge from each ``_GradScale`` node to the parameter's
    ``AccumulateGrad`` -- is built during the FORWARD, so the scaling is already baked in and
    a recompute only re-supplies activation values. Entering inside the callable additionally
    makes the recomputed forward identical, and since the view aliases ``p`` even the
    recomputed saved tensors match. (None of that holds for ``use_reentrant=True``, which
    builds no forward-time graph.)

    WHILE OPEN, ``named_parameters()`` YIELDS NON-``Parameter`` TENSORS. Nothing in the
    training loop overlaps: DDP's ``_rebuild_buckets`` runs in its ``_pre_forward``, before
    the module forward; gradient clipping, ``get_total_norm``, the optimizer step and the EMA
    update all run after backward. The one mid-rollout reader is ``ode_adjoint``'s
    ``adjoint_params``, and that path rejects weighting.

    DDP is unaffected: ``AccumulateGrad`` is a single node that autograd executes ONCE per
    backward (it sums all incoming edges into its input buffer first), so inserting a scale
    on each of the ``num_steps`` edges changes neither the node's identity nor its execution
    count -- which is exactly what DDP's hook and its ``find_unused_parameters`` graph walk
    depend on.

    Args:
        module: The velocity estimator actually read by this step (live or EMA copy).
        grad_weight: This step's ``w_k``. ``1.0`` is a no-op and skips the swap entirely, so
            an unweighted rollout runs byte-for-byte the code it ran before.

    Yields:
        None. The parameters are restored in a ``finally``.
    """
    if float(grad_weight) == 1.0:
        yield
        return

    saved: T.List[T.Tuple[torch.nn.Module, str, torch.nn.Parameter]] = []
    # Keyed by id() so tied weights resolve to ONE scaled view, hence one autograd node,
    # rather than one per occurrence.
    scaled_by_id: T.Dict[int, torch.Tensor] = {}
    try:
        for sub in module.modules():
            for pname, p in list(sub._parameters.items()):
                if p is None or not p.requires_grad:
                    continue
                view = scaled_by_id.get(id(p))
                if view is None:
                    view = grad_scale(p, grad_weight)
                    scaled_by_id[id(p)] = view
                saved.append((sub, pname, p))
                sub._parameters[pname] = view
        yield
    finally:
        for sub, pname, p in saved:
            sub._parameters[pname] = p


#: Legal values of ``RolloutSpec.grad_weight_func``. ``resolve_training_spec`` owns the
#: validation (it is torch-free and cannot call the resolver below); this tuple is the
#: resolver's own defense so an unrecognized name raises instead of silently weighting by 1.
GRAD_WEIGHT_FUNCS = ("t", "t^2", "piecewise_constant", "piecewise_linear")


def _grad_weight_at_time(
    t: float,
    grad_weight_func: str,
    grad_weight_at_t: T.Optional[T.Sequence[T.Sequence[float]]],
) -> float:
    """Evaluate ``w(t)`` for one time.

    BREAKPOINT CONVENTION: a breakpoint ``[t_j, w_j]`` takes effect AT ``t_j`` and holds until
    the next one, i.e. ``w(t) = w_j`` for ``t`` in ``[t_j, t_{j+1})`` and the last breakpoint
    at or below ``t`` wins. So ``[[0.0, 0.0], [0.78, 1.0]]`` gives ``w(0.77) = 0`` and
    ``w(0.78) = 1``. Above the final breakpoint the final value holds.

    That switch-on-``>=`` convention, together with the caller evaluating this at each step's
    t_END, is what makes ``[[0.0, 0.0], [c, 1.0]]`` produce exactly the gradient of
    ``backprop_from_t: c``: ``resolve_backprop_start_step`` retains step ``i`` iff
    ``ts[i+1] >= c``. Change either half and the two drift by one step.

    Args:
        t: ODE time in ``[0, 1]``.
        grad_weight_func: One of ``GRAD_WEIGHT_FUNCS``.
        grad_weight_at_t: ``[[t, w], ...]``, strictly increasing in ``t`` with the first entry
            at ``t = 0``. Required by the piecewise forms, unused by the closed forms.

    Returns:
        The weight at ``t``.

    Raises:
        NotImplementedError: On an unrecognized ``grad_weight_func``.
    """
    if grad_weight_func == "t":
        return float(t)
    if grad_weight_func == "t^2":
        return float(t) * float(t)

    if grad_weight_func in ("piecewise_constant", "piecewise_linear"):
        knot_ts = [float(row[0]) for row in grad_weight_at_t]
        knot_ws = [float(row[1]) for row in grad_weight_at_t]
        # -1 because bisect_right gives the insertion point AFTER equal entries, so this is
        # "index of the last knot at or below t" -- the switch-at-the-breakpoint convention.
        # Never negative: the spec requires knot_ts[0] == 0.0 and t >= 0.
        i = bisect.bisect_right(knot_ts, float(t)) - 1
        if grad_weight_func == "piecewise_constant" or i == len(knot_ts) - 1:
            # Flat above the final knot for both forms: there is no second point to
            # interpolate toward, and extrapolating a slope past the table would invent a
            # weight (possibly negative) that the config never wrote down.
            return knot_ws[i]
        span = knot_ts[i + 1] - knot_ts[i]
        frac = (float(t) - knot_ts[i]) / span
        return knot_ws[i] + frac * (knot_ws[i + 1] - knot_ws[i])

    raise NotImplementedError(
        f"unknown grad_weight_func {grad_weight_func!r}; expected one of {list(GRAD_WEIGHT_FUNCS)}. "
        f"resolve_training_spec validates this, so reaching here means the spec and this resolver drifted."
    )


def resolve_step_grad_weights(
    num_steps: int,
    t_eps: float,
    grad_weight_func: T.Optional[str] = None,
    grad_weight_at_t: T.Optional[T.Sequence[T.Sequence[float]]] = None,
    backprop_from_t: T.Optional[float] = None,
) -> T.Dict[str, T.Any]:
    """Per-step gradient weights and the truncation boundary, resolved together.

    THE one definition of both, so the number that gets LOGGED cannot disagree with what the
    samplers do. They are resolved together because they interact: a leading run of zero
    weights is exactly what ``backprop_from_t`` expresses, and the cheap way to honor it is
    the existing ``no_grad`` + ``detach`` path.

    WHY A WEIGHT AT ALL. Backprop through a long unroll of a TIED-WEIGHT network amplifies as
    it propagates back -- measured on ``singleview_dmd`` at 20 steps, ``||dL/dx_t||`` grows
    ~2x per Euler step through the middle of the trajectory and saturates near 400x, so >99.8%
    of the parameter gradient comes from ``t < 0.4``. ``backprop_from_t`` deletes those steps;
    this weights them, which is the continuous version of the same control. Treating step ``k``
    as its own network, ``w_k`` is its learning-rate multiplier: the gradient becomes
    ``sum_k w_k g_k``. See ``grad_scaled_parameters`` for how that is realized.

    WHY THE WEIGHT IS LOOKED UP AT EACH STEP'S t_END. Step ``k``'s contribution is
    ``h (dv_k/dtheta)^T a_{k+1}``, and ``a_{k+1}`` is the adjoint at ``ts[k+1]`` -- so the
    amplification governing step ``k`` is the one at its OUTPUT time. ``grad_probe`` records
    step ``k`` under the same ``t``, so a value read off that figure means the same thing in
    the weight table. It is also what makes ``[[0.0, 0.0], [c, 1.0]]`` equal
    ``backprop_from_t: c`` exactly (see ``_grad_weight_at_time``).

    RAW, NOT RENORMALIZED. The weights are used as written; nothing rescales them so they sum
    to ``num_steps``. Any such target is arbitrary when ``num_steps`` is drawn per iteration,
    and renormalizing would mean editing one breakpoint silently retunes every other step. So
    turning this on changes the gradient MAGNITUDE, which needs ``lr`` / ``grad_clip`` retuned
    deliberately -- and is why the resolved weights are logged.

    Args:
        num_steps: Integrator steps this rollout will take.
        t_eps: Start of the sampler's time grid.
        grad_weight_func: One of ``GRAD_WEIGHT_FUNCS``, or None for all-ones (disabled).
        grad_weight_at_t: ``[[t, w], ...]`` for the piecewise forms.
        backprop_from_t: Truncation threshold in ``[0, 1)``, or None.

    Returns:
        dict with:
            ``weights``:
                ``[float] * num_steps``, ``weights[k]`` for step ``k``. Exactly ``0.0`` for
                every truncated step, so the logged weights and the logged ``backprop_steps``
                describe the same rollout.
            ``backprop_start``:
                First step index that carries gradient; the union of ``backprop_from_t``'s
                boundary and the leading run of zero weights.

    Raises:
        AssertionError: If every resolved weight is 0, which would train nothing. The spec
            rejects an all-zero TABLE at startup, but whether a table resolves to all zeros
            also depends on ``num_steps`` and the grid (a nonzero ``w`` declared below
            ``t_eps + 1/num_steps`` lands on no step at all), and ``spec.py`` is torch-free so
            it cannot check that.
    """
    ts = torch.linspace(t_eps, 1.0, num_steps + 1)  # (num_steps + 1,)

    if grad_weight_func is None:
        weights = [1.0] * num_steps
    else:
        weights = [
            _grad_weight_at_time(
                t=float(ts[k + 1]),  # t_END of step k; see WHY above
                grad_weight_func=grad_weight_func,
                grad_weight_at_t=grad_weight_at_t,
            )
            for k in range(num_steps)
        ]

    backprop_start = resolve_backprop_start_step(
        num_steps=num_steps,
        t_eps=t_eps,
        backprop_from_t=backprop_from_t,
    )
    # A leading run of zeros contributes nothing to theta, so run it on the cheap path
    # instead: `no_grad` retains no activations and is never recomputed, whereas a w=0 step
    # would still build and recompute its graph before being multiplied by zero.
    leading_zeros = 0
    while leading_zeros < num_steps and weights[leading_zeros] == 0.0:
        leading_zeros += 1
    backprop_start = max(backprop_start, leading_zeros)

    # Truncated steps report 0.0 rather than their nominal weight: they are detached, so their
    # true contribution IS zero, and a logged nonzero weight there would misdescribe the run.
    weights = [0.0 if k < backprop_start else weights[k] for k in range(num_steps)]

    assert any(w > 0.0 for w in weights), (
        f"grad_weight_func={grad_weight_func!r} with grad_weight_at_t={grad_weight_at_t} and "
        f"backprop_from_t={backprop_from_t} resolved to all-zero weights at num_steps={num_steps} "
        f"(step end times {[round(float(t), 4) for t in ts[1:]]}), so this rollout would train "
        f"nothing. Declare a nonzero weight at or below the last step's t_end."
    )
    return dict(weights=weights, backprop_start=backprop_start)


class LiToDiTTrainer(base_trainer.BaseTrainer):
    def __init__(
        self,
        # for pretrained model
        pretrained_model_checkpoint_url: T.Optional[str],  # if None, will use the one in pretrained_dit_checkpoint
        num_latent: int,
        latent_mean: float,
        latent_std: float,
        sample_posterior: bool,
        std_posterior: float,
        # velocity decoder
        velocity_estimator_config: T.Dict[str, T.Any],
        #
        optim_config: T.Dict[str, T.Any],
        # img condition
        patch_encoder_name: str,
        num_cond_views: int = 1,
        cond_width_px: T.Union[int, T.List[int]] = 518,
        cond_height_px: T.Union[int, T.List[int]] = 518,
        cond_resize_antialias: bool = False,
        cond_use_patch_plucker: bool = False,
        cond_use_patch_origin: bool = False,
        cond_use_pixel_plucker: bool = False,
        # multi-view conditioning (defaults preserve single-view behavior)
        train_view_count_weights: T.Optional[T.List[float]] = None,
        valid_view_counts: T.Optional[T.List[int]] = None,
        valid_camera_states: T.Optional[T.List[bool]] = None,
        use_view_idx_embed: bool = False,
        # imf
        mode: str = "flow_matching",  # "imf"
        imf_helper_config: T.Dict[str, T.Any] = dict(),
        imf_inst_v_mode: str = "modality_head",  # "from_u"
        imf_inst_v_target: str = "itself",  # "pretrained_dit"
        pretrained_dit_checkpoint_url: str = None,
        # misc
        include_latent_coord: bool = False,
        rope_coord_mode: str = "none",  # "none" | "xyz" | "modality+xyz" | "seq_idx"
        ema_decay: float = 0.999,
        ema_decay_target: float = None,  # 0.99
        eval_ema: bool = True,
        cfg_scale: float = 1.0,
        t_eps: float = 1e-4,
        # FD / MIND distribution-matching losses (mode in {"fd", "af+fd", "e2e"}) build
        # hefty, training-only feature-decoder "judges". Set False to skip constructing
        # them (e.g. for inference); the empty ModuleLists initialized below keep all
        # attribute access valid, and strict=False loading ignores their checkpoint weights.
        build_fd_losses: bool = True,
        debug: bool = False,
    ):
        """
        Args:
            cond_width_px / cond_height_px:
                int or list of int, resolution of the conditioning image.
                if a list is given, we randomly choose one during training every iteration
                and during inference we choose the closest resolution in the list.

                The patch encoder resizes whatever it is handed TO this, so it is the
                resolution the model actually sees regardless of what the dataloader
                delivers. No parameter shape depends on it, so changing it from the
                value a checkpoint trained at loads cleanly and degrades silently.

            cond_resize_antialias:
                Low-pass filter the conditioning resize. Default False, which is the
                historical behavior and what every existing checkpoint was trained
                with. The encoder applies it only when a dimension actually SHRINKS, so
                it is a no-op on a generator that upsamples -- set it when the
                dataloader delivers more pixels than this model wants.
            cond_use_camera:
                whether to use camera pose at the conditioning

            num_cond_views:
                int, the MAXIMUM number of conditioning views. Sizes `view_idx_embed` and
                upper-bounds every k below. Training draws a per-step k in [1, num_cond_views]
                from `train_view_count_weights`; the dataset must deliver at least this many.

            train_view_count_weights:
                list of float over k = 1..len(weights), unnormalized (fed straight to
                `torch.multinomial`). None -> always k = num_cond_views, which reproduces the
                fixed `[:, :num_cond_views]` slice this used before multi-view existed.
                Front-load k=1 when single-view inference is the production case.

            valid_view_counts:
                list of int, the k values validation evaluates, crossed with
                `valid_camera_states` to form the validation grid. None -> the single-view
                validation path runs unchanged. Sampling + per-cell FID are gated by
                `optim_config["max_sampling_num_batches"]`; the per-cell loss is not.

            valid_camera_states:
                list of bool, the camera-availability states validation evaluates
                (True = cameras kept, False = cameras dropped). None -> [True]. Only
                meaningful when the patch encoder consumes cameras; asserted against that.

            use_view_idx_embed:
                Add a learned per-view bias to the conditioning tokens so cross-attention can
                tell which view a token came from -- K/V is otherwise permutation-equivariant.
                This matters even with cameras on: `img_cond_ldm_cam_transformation`
                canonicalizes only the camera ROTATION, so slot 0 sits at (r, 0, 0) with r
                varying per sample, making its plucker no view signature. With cameras dropped
                it is the only view-identity signal. Zero-init, so a checkpoint trained without
                it is reproduced exactly at step 0.

            t_eps:
                a small eps to make sure we do not sample t=0 or t=1 (unstable backward)

            velocity_estimator_config:
                target:
                params:

            pretrained_model_checkpoint_url:
                str, S3 path for pretrained tokenizer.

            pretrained_model_num_latent:
                int, number of latents used for pretrained tokenizer.

            pretrained_model_fps_multiplier:
                int, -1 means that we do not use farthest point sampling (fps).
                Otherwise, first we subsample `num_latent * fps_multiplier` of points from input points
                and then use fps to sample the `num_latent` points.

            optim_config:
                num_tokenizer_points:
                    int, number of points to compute the latent. if None, use max_num_encoder_points in the tokenizer
                st_init_coord_src:
                    "sample_xyz"
                st_num_sample_points_for_occ:
                    int, 100_000

                stg_sampling_method:
                    "heun",  how to sample latent during validation
                stg_sampling_steps:
                    int, 100
                st_sampling_method:
                    "heun", how to sample point cloud from sampled latent during validation
                st_sampling_steps:
                    int, 100

                batch_size:
                    int, suggested batch size of the dataloader
                gradient_clip_val:
                    float, gradient clipping value
                max_epochs:
                    int, if -1: inf epoch
                max_steps:
                    int, if -1: inf iterations
                num_sanity_val_steps:
                    int, number of validation steps to run before training starts, useful to make sure validation runs ok
                val_check_interval:
                    int, validation is performed every `val_check_interval` iterations
                monitor_loss_name:
                    str, name of the log of monitor, used to save model, e.g, 'loss/total_loss'

            num_latent:
                int, this specifies the number of latents that we use for the tokenization

            patch_encoder_name:

            latent_mean / latent_std:
                mean / std of the latent tokens' elements.

            include_latent_coord:
                bool, whether to include the latent coordinate (xyz) as part of the latent feature.
                The xyz is at the last 3 dimension of the new latent.

        """
        super().__init__()
        self.save_hyperparameters()
        self.t_eps = t_eps
        self.num_latent = num_latent
        self.velocity_estimator_config = velocity_estimator_config

        self.optim_config = optim_config

        self.patch_encoder_name = patch_encoder_name
        self.num_cond_views = num_cond_views
        self.cond_width_px = cond_width_px
        self.cond_height_px = cond_height_px
        self.cond_resize_antialias = cond_resize_antialias
        self.cond_use_patch_plucker = cond_use_patch_plucker
        self.cond_use_patch_origin = cond_use_patch_origin
        self.cond_use_pixel_plucker = cond_use_pixel_plucker

        # --- multi-view conditioning ---------------------------------------------------
        # k is drawn per STEP, not per sample: the patch encoder batches the q dimension, so
        # one k per forward keeps a single tensor shape across DDP ranks. Per-sample k would
        # need a cross-attention key-padding mask (struct_attn supports mode="xops" attn_bias).
        # See `resolve_view_count_weights` for what None resolves to and why it is not `[1.0]`.
        self.train_view_count_weights = torch.tensor(
            resolve_view_count_weights(
                train_view_count_weights=train_view_count_weights,
                num_cond_views=num_cond_views,
            ),
            dtype=torch.float64,
        )

        # Validation grid: (k views, keep_camera) cells, k-major. Built once -- `batch_idx %
        # len(cells)` rotation and the per-cell metric names depend on a stable order. Empty
        # turns the whole multi-view validation path off.
        _ks = list(valid_view_counts) if valid_view_counts else []
        assert all(1 <= k <= num_cond_views for k in _ks), (
            f"every valid_view_counts entry must be in [1, num_cond_views={num_cond_views}], got {_ks}"
        )
        assert len(set(_ks)) == len(_ks), f"valid_view_counts must be unique, got {_ks}"
        self.valid_camera_states = [bool(c) for c in valid_camera_states] if valid_camera_states else [True]
        assert len(set(self.valid_camera_states)) == len(self.valid_camera_states), (
            f"valid_camera_states must be unique, got {self.valid_camera_states}"
        )
        self.multiview_cells: T.List[T.Tuple[int, bool]] = [
            (int(k), cam) for k in _ks for cam in self.valid_camera_states
        ]

        # Slot i of the sliced cond bag always maps to embedding row i. The dataset draws a
        # fresh `permutation(max_q)[:num_cond_views]` per sample, so a slot carries no identity
        # beyond its position -- which is what the DiT should key on. Zero-init, so a checkpoint
        # trained without it is reproduced exactly at step 0.
        if use_view_idx_embed:
            self.view_idx_embed = torch.nn.Embedding(
                num_embeddings=num_cond_views,
                embedding_dim=int(velocity_estimator_config["params"]["dim_cond_token"]),
            )
            torch.nn.init.zeros_(self.view_idx_embed.weight)  # (num_cond_views, dim_cond_token)
        else:
            self.view_idx_embed = None

        self.mode = mode
        self.debug = debug

        self.sample_posterior = sample_posterior
        # self.latent_scale = latent_scale
        self.cfg_scale = cfg_scale
        self.use_cfg = self.cfg_scale > 1.0 and self.use_img_cond
        self.ema_decay = ema_decay
        self.eval_ema = eval_ema
        self.pretrained_model_checkpoint_url = pretrained_model_checkpoint_url
        self.std_posterior = std_posterior

        # load img encoder
        self.load_img_encoder()
        assert self.patch_encoder.uses_camera or all(self.valid_camera_states), (
            f"valid_camera_states={self.valid_camera_states} asks for a camera-dropped cell, but this "
            f"patch encoder consumes no cameras, so that cell would duplicate the camera-kept one"
        )

        # load the pretrained shape tokenizer model (on cpu first)
        self.pretrained_generator: T.Optional["LiToDiTTrainer"] = None
        self.pretrained_tokenizer: T.Optional[lito_trainer.LightTokenizationTrainer] = None

        # Checkpoints are cached under `$LITO_CACHE_DIR/checkpoints` (default `artifacts/checkpoints`),
        # shared across ranks and across restarts. `st_model_utils.fetch_checkpoint` goes through
        # `plibs.download_utils.safe_fetch`, so a shared path is safe: writers are serialized by a
        # cross-process lock, the publish is an atomic rename, and reuse is gated on a completeness
        # sentinel -- a reader only ever sees a complete file, and exactly one rank downloads.
        #
        # THIS USED TO BE A TWO-BRANCH SPLIT (a per-process `TemporaryDirectory` by default, a
        # persistent directory only under a DEBUG knob asserted single-process) held together by a
        # `contextlib.ExitStack`, whose only job was to conditionally enter the tempdir's context. The
        # tempdir existed because a shared path was not safe; it is now, so both the branch and the
        # ExitStack are gone -- and with them the `checkpoint_cache_dir` knob that selected between
        # them, and the injection that forwarded it from `LiToDiTMultiTrainer` into every generator.
        #
        # This matters most of anywhere: these checkpoints are multi-GB and are loaded in __init__ on
        # EVERY rank on EVERY restart, and under `LiToDiTMultiTrainer` each generator pulls its own.
        ckpt_cache_dir = str(cache_dirs.persistent_cache_dir("checkpoints"))
        from lito.eval_scripts.st_model_utils import load_model  # put here to prevent circular import

        if pretrained_dit_checkpoint_url is not None:
            self.pretrained_generator: "LiToDiTTrainer" = load_model(
                checkpoint_url=pretrained_dit_checkpoint_url,
                download_dir_root=ckpt_cache_dir,
                eval=True,
                freeze=True,
            )["model"]
            self.pretrained_tokenizer = self.pretrained_generator.pretrained_tokenizer
            # only keep ema to save memory
            self.pretrained_generator.velocity_estimator = self.pretrained_generator.velocity_estimator_ema.module
            self.pretrained_generator.freeze()
            self.pretrained_generator.eval()

        if pretrained_model_checkpoint_url is not None:
            self.pretrained_tokenizer: lito_trainer.LightTokenizationTrainer = load_model(
                checkpoint_url=pretrained_model_checkpoint_url,
                download_dir_root=ckpt_cache_dir,
                eval=True,
                freeze=True,
            )["model"]
            if self.pretrained_generator is not None:
                # remove to save memory
                self.pretrained_generator.pretrained_tokenizer = None

        if self.pretrained_tokenizer is None:
            # Neither source given: this trainer is being built to load a checkpoint that carries the
            # tokenizer's weights itself (`pretrained_tokenizer.*`) -- every released checkpoint, and
            # every generator `st_model_utils.load_model` or a multi-trainer `init_from` builds. Only the
            # architecture is needed here; the caller's state-dict load fills the weights.
            self.pretrained_tokenizer = lito_trainer.build_tokenizer_from_bundled_config()

        self.pretrained_tokenizer.freeze()
        self.pretrained_tokenizer.eval()

        self.include_latent_coord = include_latent_coord
        if self.include_latent_coord:
            # include_latent_coord=True gates both: (a) the tokenizer emitting latent_coord,
            # and (b) concatenating it onto the latent input feature (dl -> dl + 3).
            # The xyz-based rope modes read rope xyz from the last 3 dims of x directly,
            # so rope no longer needs separate access to latent_coord from the batch.
            self.pretrained_tokenizer.keep_latent_coord = True

        if self.optim_config.get("num_tokenizer_points", None) is None:
            self.optim_config["num_tokenizer_points"] = self.pretrained_tokenizer.max_num_encoder_points

        self.std_posterior = std_posterior if std_posterior is not None else self.pretrained_tokenizer.std_posterior

        if latent_mean is None:
            self.latent_mean = 0.0
        else:
            self.latent_mean = latent_mean

        if latent_std is None:
            self.latent_std = 1.0
        else:
            self.latent_std = latent_std

        # flow matching
        self.path = path.LinearPath()

        # improved mean flow
        self.imf_helper_config = imf_helper_config
        self.imf_helper = imeanflow.IMeanFlowHelper(
            **self.imf_helper_config,
        )
        self.imf_inst_v_mode = imf_inst_v_mode
        self.imf_inst_v_target = imf_inst_v_target
        if self.imf_inst_v_target == "itself":
            pass
        elif self.imf_inst_v_target == "pretrained_dit":
            assert self.pretrained_generator is not None
        else:
            raise NotImplementedError(self.imf_inst_v_target)

        # update the latent shape based on pretrained shape tokenizer
        self.latent_shape = self.pretrained_tokenizer.get_latent_shape()
        assert "num_latent" not in self.latent_shape, f"{list(self.latent_shape.keys())=}"
        self.latent_shape["num_latent"] = self.num_latent
        self.dim_latent = self.latent_shape["dim_latent"]

        self.latent_component_names = ["feature"]
        self.latent_start_dim_dict = dict(
            feature=0,
        )
        self.latent_num_dim_dict = dict(
            feature=self.dim_latent,
        )
        if self.include_latent_coord:
            # xyz is concatenated onto each latent token's features during training and
            # carried through to the model (and x0 at inference). Bump dim_latent + the
            # config so z_proj's input dim matches and x0 has shape (b, nl, dl + 3).
            self.latent_component_names.append("xyz")
            self.latent_start_dim_dict["xyz"] = self.dim_latent
            self.latent_num_dim_dict["xyz"] = 3
            self.dim_latent = self.dim_latent + 3
            self.latent_shape["dim_latent"] = self.dim_latent

        self.velocity_estimator_config["params"].update(self.latent_shape)

        # create dit model
        self.velocity_estimator: T.Union[dit.DiffusionTransformer, dit_imf.MultiHeadFullSelfDiffusionTransformer] = (
            config_utils.instantiate_from_config(
                self.velocity_estimator_config,
            )
        )
        if isinstance(self.velocity_estimator, dit.DiffusionTransformer):
            self.velocity_estimator.init_positional_embedding()
        elif isinstance(self.velocity_estimator, dit_imf.MultiHeadFullSelfDiffusionTransformer):
            pass
        else:
            raise NotImplementedError

        # rope coord construction mode -- how the trainer builds rope_coord_* at runtime.
        # the YAML (velocity_estimator_config) is the sole source of truth for the model's
        # rope config (use_rope, rope_dim_coord, rope_freq_bases, rope_num_feature_dims);
        # the trainer only validates that mode and model config are consistent.
        assert rope_coord_mode in {"none", "xyz", "modality+xyz", "seq_idx"}, (
            f"unknown rope_coord_mode={rope_coord_mode!r}"
        )
        self.rope_coord_mode = rope_coord_mode
        self._validate_rope_coord_mode()

        # exponential moving average
        self.velocity_estimator_ema = ModelEmaV2(self.velocity_estimator, decay=ema_decay)
        if ema_decay_target is not None:
            self.velocity_estimator_ema_target = ModelEmaV2(self.velocity_estimator, decay=ema_decay_target)
        else:
            self.velocity_estimator_ema_target = None

        # Its own EMA because it sits UPSTREAM of the DiT: eval_ema reads
        # `velocity_estimator_ema`, and feeding those averaged weights cond tokens biased by
        # the newer online embedding is a systematic train/eval mismatch.
        self.view_idx_embed_ema = (
            ModelEmaV2(self.view_idx_embed, decay=ema_decay) if self.view_idx_embed is not None else None
        )

        # fd loss (post-training distribution matching, mode="fd"). Each weight
        # gates construction and is the multiplier in fd_compute_loss — set to 0
        # to disable that branch entirely. Empty ModuleList is the natural "off"
        # state (iterates as empty, has no parameters, plays correctly with
        # .to(device) / state_dict()).
        # The MIND loss is not part of this release: its ModuleLists stay empty
        # (fd_compute_loss iterates over nothing), and a config that asks for it
        # fails here instead of silently training without it.
        self.fd_loss_rgb_fns = torch.nn.ModuleList()
        self.fd_loss_alpha_fns = torch.nn.ModuleList()
        self.mind_loss_rgb_fns = torch.nn.ModuleList()
        self.mind_loss_alpha_fns = torch.nn.ModuleList()
        self.build_fd_losses = build_fd_losses
        if self.build_fd_losses and self.mode in ["fd", "af+fd", "e2e"]:
            from lito.models.fd_loss import FDLoss  # training-only judges (feature encoders)

            if self.optim_config["loss_weight_fd_rgb"] > 1e-6:
                assert self.optim_config["fd_losses_rgb"] is not None
                for params in self.optim_config["fd_losses_rgb"]:
                    _loss_fn = FDLoss(**params)
                    self.fd_loss_rgb_fns.append(_loss_fn)
                for param in self.fd_loss_rgb_fns.parameters():
                    param.requires_grad = False
                self.fd_loss_rgb_fns.eval()

            if self.optim_config["loss_weight_fd_alpha"] > 1e-6:
                assert self.optim_config["fd_losses_alpha"] is not None
                for params in self.optim_config["fd_losses_alpha"]:
                    _loss_fn = FDLoss(**params)
                    self.fd_loss_alpha_fns.append(_loss_fn)
                for param in self.fd_loss_alpha_fns.parameters():
                    param.requires_grad = False
                self.fd_loss_alpha_fns.eval()

            for key in ("loss_weight_mind_rgb", "loss_weight_mind_alpha"):
                assert self.optim_config.get(key, 0) <= 1e-6, (
                    f"{key} > 0, but the MIND loss is not part of this release"
                )

        self.validation_rgb_gt = []
        self.validation_rgb_est = []
        self.validation_rgb_est_mf = []  # mean flow results (IMF mode only)
        self.validation_use_mf = (
            False  # set True when validation_rgb_est_mf is populated (must be consistent across ranks)
        )

        # Per-cell estimates for the (k x camera) grid; ground truth is shared with the
        # single-view `validation_rgb_gt` above. Empty dicts when the grid is off.
        self.validation_rgb_est_grid: T.Dict[T.Tuple[int, bool], T.List] = {c: [] for c in self.multiview_cells}
        self.validation_rgb_est_mf_grid: T.Dict[T.Tuple[int, bool], T.List] = {c: [] for c in self.multiview_cells}

        self.is_configure_model_called = False

        # MLX inference (lazy construction)
        self._velocity_estimator_mlx = None
        self._mlx_model_step = None
        self._mlx_use_ema = None
        self._mlx_compute_dtype = None
        self._mlx_quantize_bits = None
        self._mlx_quantize_group_size = None
        self._compiled_fwd = None  # compiled __call__ (no CFG)
        self._compiled_fwd_cfg = None  # compiled forward_with_cfg
        self._compiled_odeint_fns = {}  # keyed by (ode_method_base, use_cfg)

        # MLX patch_encoder (SpatialDinov2) — pos_embed is prebaked at one (ph, pw),
        # so the cache key includes target grid in addition to (step, dtype).
        self._patch_encoder_mlx = None
        self._mlx_dino_step = None
        self._mlx_dino_compute_dtype = None
        self._mlx_dino_target_ph = None
        self._mlx_dino_target_pw = None

    # def configure_model(self):
    #     """
    #     When training sharded models with FSDP or DeepSpeed, models should not be initialized in __init__.
    #     Instead, override the configure_model() hook.
    #
    #     Note:
    #         This hook is called during each of fit/val/test/predict stages in the same process,
    #         so ensure that implementation of this hook is idempotent,
    #         i.e., after the first time the hook is called, subsequent calls to it should be a no-op.
    #     """
    #     if self.is_configure_model_called:
    #         return None
    #     self.is_configure_model_called = True
    #
    #     # load img encoder
    #     self.load_img_encoder()
    #
    #     # load the pretrained shape tokenizer model (on cpu first)
    #     with tempfile.TemporaryDirectory(dir=".") as tmpdir:
    #         self.pretrained_tokenizer: lito_trainer.LightTokenizationTrainer = load_model(
    #             checkpoint_url=self.pretrained_model_checkpoint_url,
    #             download_dir_root=tmpdir,
    #             eval=True,
    #             freeze=True,
    #         )["model"]
    #     self.pretrained_tokenizer.freeze()
    #     self.pretrained_tokenizer.eval()
    #
    #     if self.optim_config.get("num_tokenizer_points", None) is None:
    #         self.optim_config["num_tokenizer_points"] = self.pretrained_tokenizer.max_num_encoder_points
    #
    #     if self.std_posterior is None:
    #         self.std_posterior = self.pretrained_tokenizer.std_posterior
    #
    #     # flow matching
    #     self.path = path.LinearPath()
    #
    #     # update the latent shape based on pretrained shape tokenizer
    #     self.latent_shape = self.pretrained_tokenizer.get_latent_shape()
    #     assert "num_latent" not in self.latent_shape, f"{list(self.latent_shape.keys())=}"
    #     self.latent_shape["num_latent"] = self.num_latent
    #     self.dim_latent = self.latent_shape["dim_latent"]
    #     self.velocity_estimator_config["params"].update(self.latent_shape)
    #
    #     # create dit model
    #     self.velocity_estimator: dit.DiffusionTransformer = config_utils.instantiate_from_config(
    #         self.velocity_estimator_config,
    #     )
    #     self.velocity_estimator.init_positional_embedding()
    #
    #     # exponential moving average
    #     self.velocity_estimator_ema = ModelEmaV2(self.velocity_estimator, decay=self.ema_decay)

    def normalize_latent(self, latents: torch.Tensor):
        warnings.warn("deprecated, switch to normalize_latent_v2", DeprecationWarning)
        assert len(self.latent_component_names) == 1
        return (latents - self.latent_mean) / self.latent_std

    def unnormalize_latents(self, normalized_latentss: torch.Tensor):
        warnings.warn("deprecated, switch to unnormalize_latent_v2", DeprecationWarning)
        assert len(self.latent_component_names) == 1
        return normalized_latentss * self.latent_std + self.latent_mean

    def normalize_latent_v2(
        self,
        feature: torch.Tensor,
        xyz: torch.Tensor = None,
    ) -> torch.Tensor:
        """
        Normalize individual components of latent and concatenate.

        Args:
            latents:
                (*, d)
            xyz:
                (*, 3xyz) [-1, 1]

        Returns:
            (*, d)
        """
        all_components = []
        for name in self.latent_component_names:
            if name == "feature":
                all_components.append((feature - self.latent_mean) / self.latent_std)
            elif name == "xyz":
                assert xyz is not None
                all_components.append(xyz)
            else:
                raise NotImplementedError(name)

        all_components = torch.cat(all_components, dim=-1) if len(all_components) > 1 else all_components[0]
        assert all_components.size(-1) == self.dim_latent, f"{all_components.size(-1)} != {self.dim_latent}"
        return all_components  # (*, d)

    def unnormalize_latents_v2(
        self,
        normalized_latents: torch.Tensor,
    ) -> T.Dict[str, torch.Tensor]:
        """
        Unnormalize individual components of latent and decompose into a dict

        Args:
            normalized_latents:
                (*, d)
        Returns:
            latents:
                (*, d)
            xyz:
                (*, 3xyz) [-1, 1]
        """
        assert normalized_latents.size(-1) == self.dim_latent, f"{normalized_latents.size(-1)} != {self.dim_latent}"
        out_dict = dict()
        for name in self.latent_component_names:
            sdim = self.latent_start_dim_dict[name]
            edim = sdim + self.latent_num_dim_dict[name]
            arr = normalized_latents[..., sdim:edim]  # (*, d')
            if name == "feature":
                out_dict[name] = arr * self.latent_std + self.latent_mean
            elif name == "xyz":
                out_dict[name] = arr
            else:
                raise NotImplementedError(name)
        return out_dict

    def compute_velocity_loss(
        self,
        x: torch.Tensor,
        cond_tokens: torch.Tensor = None,
        ffn_use_grad_checkpointing: T.Union[bool, int] = False,
    ) -> T.Dict[str, T.Any]:
        """
        Randomly sample t, compute xt and ut_gt, estimate ut, then compute loss

        Args:
            x:
                (b, m, d)
            cond_tokens:
                (b, num_cond_tokens, dim_cond_token) or None

        Returns:
            loss:
                (,) mse loss on the velocity
            est_ut:
                (b, m, d) estimated velocity
            t:
                (b,) sampled t [0, 1]
        """

        b, m, d = x.shape
        device = x.device

        # construct decoder input and gt decoder output
        # sample t
        t_flow = torch.rand(b, device=device) * (1 - 2 * self.t_eps) + self.t_eps  # (b,)

        # sample noise (we choose to use standard gaussian)
        x0 = torch.randn_like(x)  # (b, num_flow_points, d)
        xt, ut_gt = self.path.compute_xt_ut(t=t_flow, x0=x0, x1=x)  # (b, num_flow_points, d)

        if self.debug:
            assert t_flow.isfinite().all(), f"nan: {t_flow.isnan().any()}, inf: {t_flow.isinf().any()}"
            assert xt.isfinite().all(), f"nan: {xt.isnan().any()}, inf: {xt.isinf().any()}"
            assert ut_gt.isfinite().all(), f"nan: {ut_gt.isnan().any()}, inf: {ut_gt.isinf().any()}"

        # estimate velocity
        est_ut = self.estimate_velocity(
            t=t_flow,  # (b,)
            x=xt,  # (b, num_flow_points, d)
            cond_tokens=cond_tokens,  # (b, num_cond_tokens, dim_cond_token)
            cond_use_grad_checkpointing=self.optim_config["dit_cond_use_grad_checkpointing"],
            ffn_use_grad_checkpointing=ffn_use_grad_checkpointing,
        )  # (b, m, d)

        if self.debug:
            assert est_ut.isfinite().all(), f"nan: {est_ut.isnan().any()}, inf: {est_ut.isinf().any()}"

        # compute velocity loss for xyz_w
        loss = F.mse_loss(input=est_ut, target=ut_gt, reduction="mean")  # (,)

        if self.debug:
            assert loss.isfinite().all(), f"nan: {loss.isnan().any()}, inf: {loss.isinf().any()}"

        return dict(
            loss=loss,  # (,)
            est_ut=est_ut,  # (b, m, d)
            t=t_flow,  # (b,)
        )

    def _validate_rope_coord_mode(self):
        """
        Consistency check between `rope_coord_mode` and the YAML-configured velocity estimator.
        Runs once at the end of __init__.
        """
        mode = self.rope_coord_mode
        ve = self.velocity_estimator
        model_has_rope = getattr(ve, "use_rope", False)

        if mode == "none":
            assert not model_has_rope, (
                "rope_coord_mode='none' but velocity_estimator has use_rope=True; "
                "set use_rope=False in the velocity_estimator config"
            )
            return

        assert model_has_rope, (
            f"rope_coord_mode={mode!r} but velocity_estimator has use_rope=False; "
            "enable use_rope and set rope_dim_coord / rope_freq_bases in the velocity_estimator config"
        )
        expected_nc = {"xyz": 3, "modality+xyz": 4, "seq_idx": 1}[mode]
        assert ve.rope_dim_coord == expected_nc, (
            f"rope_coord_mode={mode!r} expects rope_dim_coord={expected_nc}, got {ve.rope_dim_coord}"
        )
        # The xyz-based modes read rope's xyz from x[..., -3:], which only contains
        # real xyz when include_latent_coord=True concatenates it onto the latent input.
        if mode in ("xyz", "modality+xyz"):
            assert self.include_latent_coord, (
                f"rope_coord_mode={mode!r} requires include_latent_coord=True so the last 3 "
                f"feature dims of x carry the xyz coord (training concat + dl+3 at inference)"
            )

        # Soft sanity check on freq_bases magnitude, per mode. Each branch is
        # self-contained so adding a new mode is localized.
        fb = ve.rope_freq_bases

        if mode == "xyz":
            # All 3 dims are normalized xyz coords ~[-1, 1]. Large freq_bases -> flat envelope.
            spatial_fb_max = float(fb) if isinstance(fb, (int, float)) else float(max(fb))
            if spatial_fb_max > 1.0:
                warnings.warn(
                    f"rope_coord_mode='xyz': rope_freq_bases (max = {spatial_fb_max}) "
                    f"is > 1. For normalized xyz in ~[-1, 1], a small freq_bases like 0.05 is "
                    f"typical; a large one produces an essentially-flat rope envelope."
                )

        elif mode == "modality+xyz":
            # Dim 0 is the discrete modality tag -- its freq_base can legitimately be large
            # (e.g. 10000) and should not trigger the warning. Dims 1..3 are xyz coords
            # ~[-1, 1], for which a large freq_base would flatten the envelope.
            if isinstance(fb, (int, float)):
                spatial_fb_max = float(fb)  # scalar broadcasts to xyz too
            else:
                spatial_fb_max = float(max(fb[1:]))  # skip modality dim (idx 0)
            if spatial_fb_max > 1.0:
                warnings.warn(
                    f"rope_coord_mode='modality+xyz': the spatial (xyz) rope_freq_bases "
                    f"(max = {spatial_fb_max}) is > 1. For normalized xyz in ~[-1, 1], a small "
                    f"freq_bases like 0.05 is typical; a large one produces an essentially-flat "
                    f"rope envelope on the xyz dims."
                )

        elif mode == "seq_idx":
            # Integer positional index in [0, num_latent). Small freq_bases -> all dims
            # oscillate at similar rates -> sharp decay near origin + fast wiggle.
            fb_max = float(fb) if isinstance(fb, (int, float)) else float(max(fb))
            if fb_max < 10.0:
                warnings.warn(
                    f"rope_coord_mode='seq_idx' (integer position indices) but rope_freq_bases "
                    f"(max = {fb_max}) is < 10. For positional indices, a large freq_bases "
                    f"like 10000 is typical."
                )

        else:
            raise NotImplementedError(f"rope_coord_mode={mode!r}")

    def construct_rope_coords(
        self,
        x: T.Optional[torch.Tensor] = None,  # (b, nl, >= 3) token tensor; xyz read from x[..., -3:]
        num_cond_tokens: int = 0,
    ) -> dict:
        """
        Build the rope_coord_* kwarg dict for the configured mode.

        Returns an empty dict when ``rope_coord_mode="none"`` so call sites can
        unconditionally ``**kwargs`` the result. For IMF, inactive segments
        (``num_<seg>_tokens == 0``) are returned as ``None``.

        This function does **not** include ``rope_use_grad_checkpointing`` in its
        return -- callers should read that from ``self.optim_config`` and pass it
        as an explicit kwarg at the velocity_estimator call.

        For the ``"xyz"`` and ``"modality+xyz"`` modes, rope reads the per-latent xyz
        directly from the last 3 feature dims of ``x`` (which are present because
        ``include_latent_coord=True`` concatenates xyz onto the latent input at training,
        and x0 has shape ``(b, nl, dl + 3)`` at inference). This works even when x is
        pure noise -- rope just consumes whatever xyz is currently in x.

        The body is a flat mode dispatcher (``if mode == ... elif ... else raise``).
        Each mode's branch has an inner
        ``if isinstance(DiT) / elif isinstance(IMF) / else raise NotImplementedError``
        to build the return dict. Adding a new mode means adding one ``elif`` block.

        Args:
            x:
                (b, nl, d), token tensor. For ``"xyz"`` / ``"modality+xyz"`` modes the
                last 3 feature dims are taken as the xyz coord. For ``"seq_idx"`` mode
                only ``(b, device)`` is read; any (b, ...) tensor works.
            num_cond_tokens:
                number of cond tokens in this call (0 if cond is None).
        """
        mode = self.rope_coord_mode
        ve = self.velocity_estimator
        dtype = torch.float32

        # --- Mode "none" -----------------------------------------------------
        # Rope disabled. Return an empty dict so callers can uniformly do
        # `rope_coord_dict.get("rope_coord_tokens")` (returns None, which matches
        # the model's kwarg default and is ignored when use_rope=False).
        if mode == "none":
            return dict()

        # --- Mode "xyz" ------------------------------------------------------
        # rope_coord_tokens = last 3 feature dims of x -- the xyz that
        # include_latent_coord concatenated onto the latent input. At inference x0
        # is pure noise, so those 3 dims start as noise; rope still rotates by
        # whatever xyz is currently in x and evolves with the ODE. For IMF, non-latent
        # segments (cond, time, cfg) get explicit zero coords -- cos(0)=1, sin(0)=0
        # is the identity rotation, same effect as "skip rope for this segment".
        elif mode == "xyz":
            assert x is not None and x.shape[-1] >= 3, (
                f"mode='xyz' needs x with last dim >= 3 (the xyz lives in x[..., -3:]); "
                f"got x={'None' if x is None else tuple(x.shape)}"
            )
            xyz = x[..., -3:].to(dtype)  # (b, nl, 3)
            b = xyz.shape[0]
            device = xyz.device

            if isinstance(ve, dit.DiffusionTransformer):
                # DiT self-attention runs on latent tokens only -- no cond/time segments.
                return dict(rope_coord_tokens=xyz)
            elif isinstance(ve, dit_imf.MultiHeadFullSelfDiffusionTransformer):
                # IMF joint self-attention mixes latent + cond + time/cfg tokens;
                # each active segment needs its own coord. Inactive segments -> None.
                def _zeros(n):
                    return torch.zeros(b, n, 3, device=device, dtype=dtype) if n > 0 else None

                return dict(
                    rope_coord_tokens=xyz,
                    rope_coord_cond=_zeros(num_cond_tokens),
                    rope_coord_t_start=_zeros(ve.num_time_start_tokens),
                    rope_coord_t_end=_zeros(ve.num_time_end_tokens),
                    rope_coord_t_delta=_zeros(ve.num_time_delta_tokens),
                    rope_coord_cfg_scale=_zeros(ve.num_cfg_scale_tokens),
                    rope_coord_cfg_start_time=_zeros(ve.num_cfg_start_time_tokens),
                    rope_coord_cfg_end_time=_zeros(ve.num_cfg_end_time_tokens),
                )
            else:
                raise NotImplementedError(f"unsupported velocity_estimator type: {type(ve).__name__}")

        # --- Mode "modality+xyz" --------------------------------------------
        # rope_coord_tokens = [modality_tag, x, y, z] (latent tag = 0), with xyz
        # read from x[..., -3:]. Prepending a discrete modality tag lets RoPE itself
        # distinguish latent (0) vs cond (+1) vs time/cfg (-1): q-k pairs from
        # different modalities get rotated by different angles on the first coord,
        # breaking the symmetry that would otherwise make e.g. cond at xyz=0 look
        # like latent at xyz=0. Requires rope_dim_coord = 4 on the model (1 tag + 3 xyz).
        elif mode == "modality+xyz":
            assert x is not None and x.shape[-1] >= 3, (
                f"mode='modality+xyz' needs x with last dim >= 3 (the xyz lives in x[..., -3:]); "
                f"got x={'None' if x is None else tuple(x.shape)}"
            )
            xyz = x[..., -3:].to(dtype)
            b, nl, _ = xyz.shape
            device = xyz.device
            # Latent tokens: tag=0 (identity rotation along the modality axis) + xyz.
            latent_tag = torch.zeros(b, nl, 1, device=device, dtype=dtype)
            rope_coord_tokens = torch.cat([latent_tag, xyz], dim=-1)  # (b, nl, 4)

            if isinstance(ve, dit.DiffusionTransformer):
                # DiT self-attn is latent-only; modality tagging is a no-op here,
                # but we still return a 4-dim coord to match rope_dim_coord=4.
                return dict(rope_coord_tokens=rope_coord_tokens)
            elif isinstance(ve, dit_imf.MultiHeadFullSelfDiffusionTransformer):
                # Non-latent segments: [tag, 0, 0, 0]. cond tag = +1, time/cfg tag = -1.
                def _seg(n, tag):
                    if n == 0:
                        return None  # segment inactive
                    mod = torch.full((b, n, 1), float(tag), device=device, dtype=dtype)
                    spatial = torch.zeros(b, n, 3, device=device, dtype=dtype)
                    return torch.cat([mod, spatial], dim=-1)  # (b, n, 4)

                return dict(
                    rope_coord_tokens=rope_coord_tokens,
                    rope_coord_cond=_seg(num_cond_tokens, tag=1),  # cond
                    rope_coord_t_start=_seg(ve.num_time_start_tokens, tag=-1),  # time
                    rope_coord_t_end=_seg(ve.num_time_end_tokens, tag=-1),
                    rope_coord_t_delta=_seg(ve.num_time_delta_tokens, tag=-1),
                    rope_coord_cfg_scale=_seg(ve.num_cfg_scale_tokens, tag=-1),  # cfg
                    rope_coord_cfg_start_time=_seg(ve.num_cfg_start_time_tokens, tag=-1),
                    rope_coord_cfg_end_time=_seg(ve.num_cfg_end_time_tokens, tag=-1),
                )
            else:
                raise NotImplementedError(f"unsupported velocity_estimator type: {type(ve).__name__}")

        # --- Mode "seq_idx" -------------------------------------------------
        # rope_coord_tokens = arange(num_latent) broadcast to (b, nl, 1) -- the
        # standard 1D positional RoPE (coord = integer token index). Use when
        # xyz isn't meaningful or you want token-order RoPE. For IMF, non-latent
        # segments get zero coords (no modality distinction).
        elif mode == "seq_idx":
            assert x is not None, "seq_idx mode requires x to infer (b, device)"
            b = x.shape[0]
            device = x.device

            if isinstance(ve, dit.DiffusionTransformer):
                num_latent = ve.num_latent
                rope_coord_tokens = (
                    torch.arange(num_latent, device=device, dtype=dtype)
                    .view(1, num_latent, 1)
                    .expand(b, num_latent, 1)
                    .contiguous()
                )  # (b, nl, 1)
                return dict(rope_coord_tokens=rope_coord_tokens)
            elif isinstance(ve, dit_imf.MultiHeadFullSelfDiffusionTransformer):
                num_latent = ve.num_latent_patch
                rope_coord_tokens = (
                    torch.arange(num_latent, device=device, dtype=dtype)
                    .view(1, num_latent, 1)
                    .expand(b, num_latent, 1)
                    .contiguous()
                )  # (b, nl, 1)

                # Non-latent IMF segments: zero coord (identity rotation).
                def _zeros(n):
                    return torch.zeros(b, n, 1, device=device, dtype=dtype) if n > 0 else None

                return dict(
                    rope_coord_tokens=rope_coord_tokens,
                    rope_coord_cond=_zeros(num_cond_tokens),
                    rope_coord_t_start=_zeros(ve.num_time_start_tokens),
                    rope_coord_t_end=_zeros(ve.num_time_end_tokens),
                    rope_coord_t_delta=_zeros(ve.num_time_delta_tokens),
                    rope_coord_cfg_scale=_zeros(ve.num_cfg_scale_tokens),
                    rope_coord_cfg_start_time=_zeros(ve.num_cfg_start_time_tokens),
                    rope_coord_cfg_end_time=_zeros(ve.num_cfg_end_time_tokens),
                )
            else:
                raise NotImplementedError(f"unsupported velocity_estimator type: {type(ve).__name__}")

        else:
            raise NotImplementedError(f"rope_coord_mode={mode!r}")

    def estimate_velocity(
        self,
        t: torch.Tensor,
        x: torch.Tensor,
        cond_tokens: torch.Tensor = None,
        cond_drop_ids: torch.Tensor = None,
        cond_use_grad_checkpointing: bool = False,
        ffn_use_grad_checkpointing: T.Union[bool, int] = False,
        use_ema: bool = False,
    ):
        """
        Estimate the flow matching velocity at t given xt=x

        Args:
            t:
                (,) or (b,)
            x:
                (b, m, d)
            cond_tokens:
                (b, num_cond_tokens, dim_cond_tokens)
            use_ema:
                read ``velocity_estimator_ema`` instead of the live weights. Same
                selector ``estimate_velocity_sampling`` already offers; added here so a
                caller that needs guidance / a forced ``cond_drop_ids`` (i.e.
                ``_e2e_estimate_velocity``) can also choose a weight copy. Default False,
                so every existing caller is unaffected.
        Returns:
            velocity:
                (b, m, d)
        """
        model = self.velocity_estimator_ema.module if use_ema else self.velocity_estimator
        assert isinstance(model, dit.DiffusionTransformer)

        b, m, d = x.shape
        t = t.expand(b)  # (b,)

        rope_coord_dict = self.construct_rope_coords(
            x=x,
            num_cond_tokens=cond_tokens.shape[1] if cond_tokens is not None else 0,
        )
        rope_use_grad_checkpointing = self.optim_config.get("rope_use_grad_checkpointing", False)
        rmsnorm_use_grad_checkpointing = self.optim_config.get("rmsnorm_use_grad_checkpointing", False)

        est_ut = model(
            tokens=x,  # (b, m, dim_point)
            t=t,  # (b,)
            cond=cond_tokens,  # (b, num_cond_tokens, dim_cond_token)
            cond_drop_ids=cond_drop_ids,  # (b, )
            cond_use_grad_checkpointing=cond_use_grad_checkpointing,
            ffn_use_grad_checkpointing=ffn_use_grad_checkpointing,
            debug=self.debug,
            rope_coord_tokens=rope_coord_dict.get("rope_coord_tokens"),
            rope_use_grad_checkpointing=rope_use_grad_checkpointing,
            rmsnorm_use_grad_checkpointing=rmsnorm_use_grad_checkpointing,
        )  # (b, m, d)

        if self.debug:
            assert est_ut.isfinite().all(), f"nan: {est_ut.isnan().any()}, inf: {est_ut.isinf().any()}"

        return est_ut

    @torch.no_grad()
    def estimate_velocity_sampling(
        self,
        t: torch.Tensor,
        x: torch.Tensor,
        use_ema: bool,
        use_cfg: bool,
        cfg_scale: float,
        cond_tokens: torch.Tensor = None,
        cond_drop_ids: torch.Tensor = None,
    ):
        """
        Estimate the flow matching velocity at t given xt=x in inference

        Args:
            t:
                (,) or (b,)
            x:
                (b, m, d)
            cond_tokens:
                (b, num_cond_tokens, dim_cond_tokens)
        Returns:
            velocity:
                (b, m, d)
        """
        assert isinstance(self.velocity_estimator, dit.DiffusionTransformer)

        b, m, d = x.shape
        t = t.expand(b)  # (b,)

        # determine the forward function
        if use_ema:
            if use_cfg:
                model_fn = self.velocity_estimator_ema.module.forward_with_cfg
            else:
                model_fn = self.velocity_estimator_ema.module
        else:
            if use_cfg:
                model_fn = self.velocity_estimator.forward_with_cfg
            else:
                model_fn = self.velocity_estimator

        rope_coord_dict = self.construct_rope_coords(
            x=x,
            num_cond_tokens=cond_tokens.shape[1] if cond_tokens is not None else 0,
        )
        rope_use_grad_checkpointing = self.optim_config.get("rope_use_grad_checkpointing", False)

        if use_cfg:
            est_ut = model_fn(
                tokens=x,  # (b, m, dim_point)
                t=t,  # (b,)
                cond=cond_tokens,  # (b, num_cond_tokens, dim_cond_token)
                cond_drop_ids=cond_drop_ids,  # (b, )
                debug=self.debug,
                cfg_scale=cfg_scale,
                rope_coord_tokens=rope_coord_dict.get("rope_coord_tokens"),
                rope_use_grad_checkpointing=rope_use_grad_checkpointing,
            )
        else:
            est_ut = model_fn(
                tokens=x,  # (b, m, dim_point)
                t=t,  # (b,)
                cond=cond_tokens,  # (b, num_cond_tokens, dim_cond_token)
                cond_drop_ids=cond_drop_ids,  # (b, )
                debug=self.debug,
                rope_coord_tokens=rope_coord_dict.get("rope_coord_tokens"),
                rope_use_grad_checkpointing=rope_use_grad_checkpointing,
            )  # (b, m, d)

        if self.debug:
            assert est_ut.isfinite().all(), f"nan: {est_ut.isnan().any()}, inf: {est_ut.isinf().any()}"

        return est_ut

    def sampling(
        self,
        *,
        x0: torch.Tensor,
        num_steps: int,
        use_ema: bool,
        cfg_scale: float,
        cond_tokens: torch.Tensor = None,
        method: str = None,
        rtol: float = 1e-3,
        atol: float = 1e-4,
        printout: bool = False,
    ):
        """
        Sample shape token using flow matching

        Args:
            num_steps:
                number of INTEGRATOR STEPS. For the fixed-step methods
                (``"euler"`` / ``"heun"``) that is exactly how many velocity updates
                run. For an adaptive torchdiffeq method (``"dopri5"``) ``ts`` is the set
                of OUTPUT times and the solver chooses its own steps, so the count only
                decides how many intermediates are produced -- and only the last is
                returned.
            x0:
                (b, num_tokens, d)  initial noise
            cond_tokens:
                (b, num_cond_tokens, dim_cond_token)  conditioning tokens
            method:
                see torchdiffeq, e.g, `dopri5`, `euler`.  None: use the default dopri5
        Returns:
            sampled_x:
                (b, num_tokens, d)

        """

        if self.mode == "flow_matching":
            return self.flow_matching_sampling(
                num_steps=num_steps,
                x0=x0,
                use_ema=use_ema,
                cfg_scale=cfg_scale,
                cond_tokens=cond_tokens,
                method=method,
                rtol=rtol,
                atol=atol,
                printout=printout,
            )
        elif self.mode in ["imf", "tvm", "af"]:
            return self.imf_instantaneous_sampling(
                num_steps=num_steps,
                x0=x0,
                use_ema=use_ema,
                cfg_scale=cfg_scale,
                cond_tokens=cond_tokens,
                method=method,
                printout=printout,
            )
        else:
            raise NotImplementedError(self.mode)

    def flow_matching_sampling(
        self,
        num_steps: int,
        x0: torch.Tensor,
        use_ema: bool,
        cfg_scale: float,
        cond_tokens: torch.Tensor = None,
        method: str = None,
        rtol: float = 1e-3,
        atol: float = 1e-4,
        printout: bool = False,
    ):
        """
        Sample shape token using flow matching

        ``ts`` is built with ``num_steps + 1`` points because ``ode_solvers.odeint`` takes
        ``len(ts) - 1`` steps -- so ``num_steps`` means what it says. It previously passed
        ``num_steps`` points and therefore ran one step fewer than asked.

        Args:
            num_steps:
                number of INTEGRATOR STEPS. For the fixed-step methods
                (``"euler"`` / ``"heun"``) that is exactly how many velocity updates
                run. For an adaptive torchdiffeq method (``"dopri5"``) ``ts`` is the set
                of OUTPUT times and the solver chooses its own steps, so the count only
                decides how many intermediates are produced -- and only the last is
                returned.
            x0:
                (b, num_tokens, d)  initial noise
            cond_tokens:
                (b, num_cond_tokens, dim_cond_token)  conditioning tokens
            method:
                see torchdiffeq, e.g, `dopri5`, `euler`.  None: use the default dopri5
        Returns:
            sampled_x:
                (b, num_tokens, d)

        """

        b, num_tokens, d = x0.shape
        device = x0.device

        use_cfg = (cfg_scale > 1.0) and (cond_tokens is not None)

        if use_cfg:
            assert cond_tokens is not None

            n = len(x0)
            x0 = torch.cat([x0, x0], 0)
            cond_tokens = torch.cat([cond_tokens, cond_tokens], 0)
            drop_ids_1 = torch.zeros(n, dtype=torch.bool, device=device)
            drop_ids_2 = torch.ones(n, dtype=torch.bool, device=device)
            cond_drop_ids = torch.cat([drop_ids_1, drop_ids_2], 0)  # drop cond_tokens for the second half
        else:
            cond_drop_ids = None

        # construct the velocity function
        func = lambda t, x: self.estimate_velocity_sampling(
            t=t,
            x=x,
            use_ema=use_ema,
            use_cfg=use_cfg,
            cfg_scale=cfg_scale,
            cond_tokens=cond_tokens,
            cond_drop_ids=cond_drop_ids,
        )

        # construct the ts -- num_steps + 1 POINTS gives num_steps STEPS, since
        # ode_solvers.odeint integrates over len(ts) - 1 intervals.
        if method == "euler":
            ts = torch.linspace(self.t_eps, 1, num_steps + 1, device=device)  # (num_steps + 1,)
        elif method == "heun":
            ts = torch.linspace(self.t_eps, 1, num_steps + 1, device=device)  # (num_steps + 1,)
        elif method.startswith("heun_"):
            # heun_alpha
            a = float(method.split("heun_", 1)[1])

            # construct nonuniform ts (see https://arxiv.org/pdf/2206.00364 eq5)
            s_max, _ = self.path.compute_sigma_t(t=0)
            s_min, _ = self.path.compute_sigma_t(t=1)
            # N points, hence N - 1 steps, so N = num_steps + 1. This also keeps the
            # i / (N - 1) below well defined: N == 1 used to divide by zero.
            N = num_steps + 1
            stds = [(s_max ** (1 / a) + i / (N - 1) * (s_min ** (1 / a) - s_max ** (1 / a))) ** a for i in range(N)]
            stds = torch.tensor(stds, dtype=x0.dtype, device=device)
            ts = self.path.compute_t(sigma_t=stds)
        else:
            ts = torch.linspace(self.t_eps, 1, num_steps + 1, device=device)  # (num_steps + 1,)

        sampled_x = ode_solvers.odeint(
            func=func,
            x0=x0,
            ts=ts,
            method=method,
            rtol=rtol,
            atol=atol,
            printout=printout,
        )  # (b, num_points, d)

        if use_cfg:
            sampled_x, _ = sampled_x.chunk(2, dim=0)

        # remove latent coord (as the decoder does not need it)
        # if self.include_latent_coord:
        #     sampled_x = sampled_x[..., :-3]

        return sampled_x

    @torch.no_grad()
    def imf_sampling(
        self,
        x0: torch.Tensor,  # (b, nl, d) initial noise
        use_ema: bool,
        cfg_scale: float,  # guidance scale, >= 1
        cfg_start_time: float = 0.0,
        cfg_end_time: float = 1.0,
        cond_tokens: torch.Tensor = None,  # (b, nc, dc)
        num_steps: int = 1,
        method: str = "euler",
        printout: bool = False,
    ):
        return self.imf_sampling_with_grad(
            x0=x0,
            use_ema=use_ema,
            cfg_scale=cfg_scale,
            cfg_start_time=cfg_start_time,
            cfg_end_time=cfg_end_time,
            cond_tokens=cond_tokens,
            num_steps=num_steps,
            method=method,
            printout=printout,
        )

    def _imf_integrator_step(
        self,
        model: torch.nn.Module,
        x: torch.Tensor,  # (b, nl, d)
        t_start: torch.Tensor,  # (,)
        t_end: torch.Tensor,  # (,)
        cond_tokens: T.Optional[torch.Tensor],  # (b, nc, dc)
        cfg_scale_t: torch.Tensor,  # (b,)
        cfg_start_t: torch.Tensor,  # (b,)
        cfg_end_t: torch.Tensor,  # (b,)
        autocast_enabled: bool,
        ffn_use_grad_checkpointing: T.Union[bool, int] = False,
        grad_weight: float = 1.0,
    ) -> torch.Tensor:
        """One mean-flow Euler step: ``x(t_end) = x(t_start) + (t_end - t_start) * u``.

        Split out of ``imf_sampling_with_grad`` so the loop body is a single callable
        that ``torch.utils.checkpoint`` can wrap (the ``per_step_grad_ckpt`` path),
        exactly as ``_e2e_integrator_step`` serves ``e2e_sample_latent_with_grad``.
        Both grad strategies therefore integrate identical dynamics.

        ``u`` is the MEAN velocity over ``[t_start, t_end]`` (the u-head), not an
        instantaneous velocity, so the update is exact for the interval rather than a
        first-order approximation of it -- which is why one step suffices.

        The accumulation is fp32: the caller disables autocast at the loop boundary and
        this function re-enables it (per ``autocast_enabled``) only around the network
        forward, then upcasts ``u`` before the update.

        Args:
            model:
                The IMF velocity estimator (live or EMA copy).
            x:
                (b, nl, d), current state at ``t_start``.
            t_start:
                (,), interval start, broadcast to (b,) for the model.
            t_end:
                (,), interval end.
            cond_tokens:
                (b, nc, dc), conditioning tokens, or None.
            cfg_scale_t:
                (b,), guidance scale as model conditioning.
            cfg_start_t:
                (b,), start of the guidance interval.
            cfg_end_t:
                (b,), end of the guidance interval.
            autocast_enabled:
                Whether to re-enable autocast for the network forward. Captured by the
                caller BEFORE it disables autocast, so a checkpoint recompute (which
                runs during backward, outside the caller's context) uses the same
                precision as the original forward.
            ffn_use_grad_checkpointing:
                bool or every-n-layers int, forwarded to the network.
            grad_weight:
                PER-STEP GRADIENT WEIGHT ``w_k``; 1.0 leaves this step exactly as it was.
                Applied to ``model``'s parameters and to ``cond_tokens`` -- everything this
                step reads except the state -- so the step's own contribution to
                ``dL/dtheta`` is scaled by ``w_k`` while the adjoint handed back to the
                earlier steps is untouched. See ``grad_scaled_parameters``.

                Entered HERE rather than by the caller because this function is what
                ``torch.utils.checkpoint`` wraps, so a recompute re-enters it.

        Returns:
            (b, nl, d), state at ``t_end``, fp32.
        """
        b = x.shape[0]

        # RoPE coords are rebuilt from the CURRENT x, deliberately NOT hoisted out of
        # the sampling loop: in the "xyz" / "modality+xyz" modes construct_rope_coords
        # reads the xyz out of x[..., -3:], and the Euler update below rewrites those
        # dims every step. Hoisting would rotate every step by the INITIAL noise's xyz
        # (silently, and only for num_steps > 1). Every other velocity path here
        # -- estimate_velocity, imf_compute_inst_velocity, _e2e_estimate_velocity --
        # likewise builds it per call, and it is cheap: a slice, a cat and a few zeros.
        if self.rope_coord_mode == "none":
            rope_coord_dict = dict()
        else:
            rope_coord_dict = self.construct_rope_coords(
                x=x,  # (b, nl, d), current state -- not x0
                num_cond_tokens=cond_tokens.shape[1] if cond_tokens is not None else 0,
            )

        with torch.autocast(device_type=x.device.type, enabled=autocast_enabled):
            # Value-identical; scales only the gradient reaching the patch encoder from THIS
            # step. Done here rather than by the caller so it is inside the checkpointed
            # region, alongside the parameter scaling.
            cond_tokens = grad_scale(cond_tokens, grad_weight) if cond_tokens is not None else None  # (b, nc, dc)
            with grad_scaled_parameters(model, grad_weight):
                u = model(
                    tokens=x,  # (b, nl, d)
                    t_start=t_start.reshape(1).expand(b),  # (b,)
                    t_end=t_end.reshape(1).expand(b),  # (b,)
                    cfg_scale=cfg_scale_t,  # (b,)
                    cfg_start_time=cfg_start_t,  # (b,)
                    cfg_end_time=cfg_end_t,  # (b,)
                    cond=cond_tokens,  # (b, nc, dc)
                    # Deterministic by construction, so the checkpoint recompute reproduces
                    # this forward bit-for-bit: dit_imf builds its ConditionEmbedder with
                    # cond_drop_prob=0 and drops only when that is > 0 or an explicit mask
                    # is given. Contrast _e2e_estimate_velocity, which must force
                    # cond_drop_ids=0 because the plain DiT embedder does randomize.
                    cond_drop_mask=None,
                    modality_idxs=[0],  # u-head (mean velocity)
                    attn_backend=None,  # no need for jvp
                    rope_coord_tokens=rope_coord_dict.get("rope_coord_tokens"),
                    rope_coord_cond=rope_coord_dict.get("rope_coord_cond"),
                    rope_coord_t_start=rope_coord_dict.get("rope_coord_t_start"),
                    rope_coord_t_end=rope_coord_dict.get("rope_coord_t_end"),
                    rope_coord_t_delta=rope_coord_dict.get("rope_coord_t_delta"),
                    rope_coord_cfg_scale=rope_coord_dict.get("rope_coord_cfg_scale"),
                    rope_coord_cfg_start_time=rope_coord_dict.get("rope_coord_cfg_start_time"),
                    rope_coord_cfg_end_time=rope_coord_dict.get("rope_coord_cfg_end_time"),
                    rope_use_grad_checkpointing=self.optim_config.get("rope_use_grad_checkpointing", False),
                    ffn_use_grad_checkpointing=ffn_use_grad_checkpointing,
                )[0]  # (b, nl, d)

        # (1, 1, 1) rather than (b, 1, 1): t_start / t_end are scalars here, and every
        # batch entry shares the same interval, so this broadcasts to the identical
        # values the per-sample form produced.
        h = (t_end - t_start).reshape(1, 1, 1).float()  # (1, 1, 1)
        return x.float() + h * u.float()  # (b, nl, d)

    def resolve_backprop_start_step(
        self,
        num_steps: int,
        backprop_from_t: T.Optional[float],
    ) -> int:
        """This generator's truncation boundary; see ``resolve_backprop_start_step``.

        A convenience for callers that hold a generator rather than its ``t_eps`` --
        ``_StepContext.rollout`` uses it to report ``backprop_steps``.

        Args:
            num_steps: Integrator steps this rollout will take.
            backprop_from_t: Truncation threshold in ``[0, 1)``, or None for full backprop.

        Returns:
            First step index that carries gradient.
        """
        return resolve_backprop_start_step(
            num_steps=num_steps,
            t_eps=self.t_eps,
            backprop_from_t=backprop_from_t,
        )

    def resolve_step_grad_weights(
        self,
        num_steps: int,
        grad_weight_func: T.Optional[str] = None,
        grad_weight_at_t: T.Optional[T.Sequence[T.Sequence[float]]] = None,
        backprop_from_t: T.Optional[float] = None,
    ) -> T.Dict[str, T.Any]:
        """This generator's per-step weights and truncation boundary; see the module function.

        A convenience for callers that hold a generator rather than its ``t_eps`` --
        ``_StepContext.rollout`` uses it to REPORT ``backprop_steps`` and the weight summary,
        so those numbers come from the same helper the samplers weight with.

        Args:
            num_steps: Integrator steps this rollout will take.
            grad_weight_func: One of ``GRAD_WEIGHT_FUNCS``, or None for all ones.
            grad_weight_at_t: ``[[t, w], ...]`` for the piecewise forms.
            backprop_from_t: Truncation threshold in ``[0, 1)``, or None.

        Returns:
            ``dict(weights=[float] * num_steps, backprop_start=int)``.
        """
        return resolve_step_grad_weights(
            num_steps=num_steps,
            t_eps=self.t_eps,
            grad_weight_func=grad_weight_func,
            grad_weight_at_t=grad_weight_at_t,
            backprop_from_t=backprop_from_t,
        )

    def imf_sampling_with_grad(
        self,
        x0: torch.Tensor,  # (b, nl, d) initial noise
        use_ema: bool,
        cfg_scale: float,  # guidance scale, >= 1
        cfg_start_time: float = 0.0,
        cfg_end_time: float = 1.0,
        cond_tokens: torch.Tensor = None,  # (b, nc, dc)
        num_steps: int = 1,
        method: str = "euler",
        printout: bool = False,
        ffn_use_grad_checkpointing: T.Union[bool, int] = False,
        grad_method: str = "unrolled",
        grad_probe: T.Optional[T.Dict[int, T.Dict[str, T.Any]]] = None,
        backprop_from_t: T.Optional[float] = None,
        grad_weight_func: T.Optional[str] = None,
        grad_weight_at_t: T.Optional[T.Sequence[T.Sequence[float]]] = None,
    ):
        """
        Sample shape tokens using improved mean flow.

        Unlike standard FM sampling which doubles the batch for CFG, iMF has
        guidance distilled into the model via cfg_scale conditioning during
        training.  We use the u-head (mean velocity, modality 0) with simple
        Euler integration.

        Two interchangeable backprop strategies share one step function
        (``_imf_integrator_step``) so they integrate identical dynamics:

        - ``unrolled``: plain autograd through every step. O(num_steps) activation
          memory (pair with ``ffn_use_grad_checkpointing`` to bound it). The default,
          and what this method did before ``grad_method`` existed.
        - ``per_step_grad_ckpt``: wrap each step in ``torch.utils.checkpoint`` ->
          ~one step's activations regardless of num_steps, with exact discrete
          gradients, at the cost of one extra forward per step. Prefer this once
          ``num_steps`` is more than 1 or 2.

        There is deliberately no ``ode_adjoint`` counterpart to
        ``e2e_sample_latent_with_grad``: the continuous adjoint assumes
        ``dx/dt = f(t, x)``, whereas the u-head returns the MEAN velocity over the
        interval ``[t_start, t_end]``. Mean flow is not an ODE in that sense, so a
        continuous reverse-solve does not apply to it.

        Args:
            x0:
                (b, nl, d) initial noise.
            use_ema:
                If True, use EMA model weights.
            cfg_scale:
                Classifier-free guidance scale (>= 1). Passed as input
                conditioning to the model.
            cfg_start_time:
                Start of the guidance interval [0, 1].
            cfg_end_time:
                End of the guidance interval [0, 1].
            cond_tokens:
                (b, nc, dc) conditioning tokens (image features).
            num_steps:
                Number of Euler STEPS (>= 1). Default 1 (single-step generation).
            method:
                ``"euler"`` for uniform timesteps.
            printout:
                If True, print progress with tqdm.
            ffn_use_grad_checkpointing:
                bool or every-n-layers int. Recompute each transformer block's
                FFN in backward to save activation memory during a differentiable
                rollout (the G step). No effect under ``no_grad`` sampling.
                Composes with ``per_step_grad_ckpt`` (nested recompute).
            grad_method:
                ``"unrolled"`` | ``"per_step_grad_ckpt"``. No effect under ``no_grad``
                (there is no backward to trade compute against).
            grad_probe:
                DIAGNOSTIC, opt-in. ``{k: {"t": t_k, "norm": ||dL/dx_k||}}`` for
                ``k = 1..num_steps``, filled by backward hooks so the caller must read it
                AFTER ``backward()`` returns, and empty under ``no_grad``. See
                ``e2e_sample_latent_with_grad`` for what the profile means; the mean-flow
                states are hooked identically.
            backprop_from_t:
                Truncated backprop by TIME: steps whose output time is below this run under
                ``no_grad`` and are detached. None = full backprop. See
                ``resolve_backprop_start_step``; the mean-flow states are truncated
                identically.
            grad_weight_func / grad_weight_at_t:
                PER-STEP GRADIENT WEIGHTS ``w(t)``: step ``k``'s own contribution to
                ``dL/dtheta`` is scaled by ``w_k`` while the adjoint reaching the earlier
                steps is untouched. None (default) = all ones. Composes with
                ``backprop_from_t``. See ``resolve_step_grad_weights`` and
                ``grad_scaled_parameters``; the mean-flow steps are weighted identically.

        Returns:
            sampled_x:
                (b, nl, d)
        """
        if method != "euler":
            raise ValueError(f"imf_sampling only supports 'euler', got '{method}'")
        if grad_method not in ("unrolled", "per_step_grad_ckpt"):
            raise NotImplementedError(
                f"unknown imf grad_method: {grad_method!r} (expected 'unrolled' or 'per_step_grad_ckpt')"
            )
        # Without this, num_steps=0 gives ts=[t_eps], skips the loop entirely and
        # silently returns the input noise as though it were a sample.
        assert num_steps >= 1, f"num_steps must be >= 1, got {num_steps}"

        b, num_tokens, d = x0.shape
        device = x0.device

        # select model
        if use_ema:
            model = self.velocity_estimator_ema.module
        else:
            model = self.velocity_estimator

        # Asserted on the model actually used: with use_ema=True that is the EMA copy,
        # so checking only self.velocity_estimator would look at the wrong module.
        assert isinstance(model, dit_imf.MultiHeadFullSelfDiffusionTransformer), (
            f"imf sampling needs a MultiHeadFullSelfDiffusionTransformer, got {type(model).__name__}"
        )

        # num_steps + 1 POINTS gives num_steps STEPS. Deliberate, and now the convention
        # every sampler here shares -- this one always had it right while
        # `flow_matching_sampling` / `imf_instantaneous_sampling` / the e2e sampler passed
        # `num_steps` points and quietly ran one step fewer than asked.
        ts = torch.linspace(self.t_eps, 1.0, num_steps + 1, dtype=torch.float, device=device)  # (num_steps + 1,)

        # prepare per-batch cfg tensors
        cfg_scale_t = torch.full((b,), cfg_scale, dtype=torch.float, device=device)  # (b,)
        cfg_start_t = torch.full((b,), cfg_start_time, dtype=torch.float, device=device)  # (b,)
        cfg_end_t = torch.full((b,), cfg_end_time, dtype=torch.float, device=device)  # (b,)

        # Captured BEFORE autocast is disabled below, and handed to the step explicitly
        # rather than re-queried inside it: a per_step_grad_ckpt recompute runs during
        # backward, long after this `with` block has exited, and must use the same
        # precision as the original forward. Queried for THIS device -- the legacy no-arg
        # form reports the CUDA state whatever the tensor's device.
        autocast_enabled = torch.is_autocast_enabled(device.type)

        # Euler integration with mean velocity u-head
        with torch.autocast(device_type=device.type, enabled=False):
            x = x0.float()
            steps = range(num_steps)
            if printout:
                from tqdm import tqdm

                steps = tqdm(steps, desc="imf_sampling")

            # Resolved ONCE, outside the loop: the boundary and the weights are properties of
            # the grid, and recomputing them per step would invite them to disagree with what
            # is logged.
            resolved = resolve_step_grad_weights(
                num_steps=num_steps,
                t_eps=self.t_eps,
                grad_weight_func=grad_weight_func,
                grad_weight_at_t=grad_weight_at_t,
                backprop_from_t=backprop_from_t,
            )
            step_weights = resolved["weights"]  # (num_steps,) floats
            backprop_start = resolved["backprop_start"]
            for i in steps:
                step_kwargs = dict(
                    model=model,
                    x=x,  # (b, nl, d)
                    t_start=ts[i],  # (,)
                    t_end=ts[i + 1],  # (,)
                    cond_tokens=cond_tokens,  # (b, nc, dc)
                    cfg_scale_t=cfg_scale_t,  # (b,)
                    cfg_start_t=cfg_start_t,  # (b,)
                    cfg_end_t=cfg_end_t,  # (b,)
                    autocast_enabled=autocast_enabled,
                    ffn_use_grad_checkpointing=ffn_use_grad_checkpointing,
                )
                if i < backprop_start:
                    # Truncated: no graph, so no activations retained and no recompute in
                    # backward. The VALUES are unchanged -- `no_grad` does not alter numerics
                    # -- so only the gradient path differs from a full rollout.
                    with torch.no_grad():
                        x = self._imf_integrator_step(**step_kwargs)  # (b, nl, d)
                    x = x.detach()
                    continue
                # Only for the retained steps: a truncated step runs the default 1.0 above,
                # which keeps its `no_grad` forward free of the swap entirely.
                step_kwargs["grad_weight"] = step_weights[i]
                if grad_method == "per_step_grad_ckpt":
                    # use_reentrant=False is load-bearing twice over: it is what forwards
                    # kwargs to the function at all, and what propagates gradients into
                    # kwarg tensors like cond_tokens (so the image encoder still trains).
                    x = torch.utils.checkpoint.checkpoint(
                        self._imf_integrator_step,
                        use_reentrant=False,
                        **step_kwargs,
                    )  # (b, nl, d)
                else:
                    x = self._imf_integrator_step(**step_kwargs)  # (b, nl, d)
                if grad_probe is not None and x.requires_grad:
                    # 1-based, so x_N (the returned sample, at t = 1) lands at num_steps.
                    # Keyed rather than appended: hooks fire in reverse topological order.
                    # `w` travels with `t` so a plot can show the effective gradient next to
                    # the raw one; see the fm sampler for why both are wanted.
                    grad_probe[i + 1] = dict(t=float(ts[i + 1]), w=float(step_weights[i]))
                    x.register_hook(_make_step_grad_probe_hook(probe=grad_probe, step_index=i + 1))

            # remove latent coord (as the decoder does not need it)
            # if self.include_latent_coord:
            #     x = x[..., :-3]

        return x

    @torch.no_grad()
    def imf_instantaneous_sampling(
        self,
        x0: torch.Tensor,  # (b, nl, d) initial noise
        use_ema: bool,
        cfg_scale: float,
        cond_tokens: torch.Tensor = None,  # (b, nc, dc)
        num_steps: int = 100,
        method: str = "euler",
        printout: bool = False,
    ):
        """Sample shape tokens using the IMF model as an instantaneous velocity predictor.

        Unlike ``imf_sampling`` which uses mean velocity (``t_start != t_end``),
        this method calls the model with ``t_start = t_end`` at each step so
        that it predicts the instantaneous velocity, then integrates with a
        standard ODE solver.  This provides a flow-matching baseline for
        quality comparison against the 1-step mean-flow result.

        Args:
            x0: Initial noise. (b, nl, d)
            use_ema: If True, use EMA model weights.
            cfg_scale: Classifier-free guidance scale (>= 1).
            cond_tokens: Conditioning tokens (image features). (b, nc, dc)
            num_steps: Number of ODE steps.
            method: ODE solver method (``"euler"``, ``"heun"``, etc.).
            printout: If True, print progress.
        Returns:
            Sampled latents. (b, nl, d)
        """
        b, num_tokens, d = x0.shape
        device = x0.device

        cfg_scale_t = torch.full((b,), cfg_scale, dtype=torch.float, device=device)  # (b,)

        def velocity_fn(t, x):
            t_b = t.expand(b)  # (b,)
            return self.imf_compute_inst_velocity(
                xr=x,  # (b, nl, d)
                t_start=t_b,  # (b,)
                cfg_scale=cfg_scale_t,  # (b,)
                cond_tokens=cond_tokens,  # (b, nc, dc)
                cond_drop_mask=None,
                use_ema=use_ema,
            )  # (b, nl, d)

        # num_steps + 1 POINTS gives num_steps STEPS: ode_solvers.odeint integrates over
        # len(ts) - 1 intervals.
        ts = torch.linspace(self.t_eps, 1.0, num_steps + 1, device=device)  # (num_steps + 1,)

        sampled_x = ode_solvers.odeint(
            func=velocity_fn,
            x0=x0,
            ts=ts,
            method=method,
            printout=printout,
        )  # (b, nl, d)

        # remove latent coord (as the decoder does not need it)
        # if self.include_latent_coord:
        #     sampled_x = sampled_x[..., :-3]

        return sampled_x

    def imf_compute_loss(
        self,
        x: torch.Tensor,
        cond_tokens: torch.Tensor = None,
    ):
        """
        Compute the improved mean flow loss.

        Args:
            x:
                (b, m, d) normalized latent
            cond_tokens:
                (b, num_cond_tokens, dim_cond_token)
        Returns:
            loss:
                (,) mse loss on the velocity

        Algorithm:
            what we need to compute the loss
                1. v_c = fn(zr, r, t=r, cfg_scale, cond), no_grad, conditioned instantaneous velocity at time t, for both v_g and jvp computation.
                2. v_u = fn(zr, r, t=r, cfg_scale, none), no_grad, unconditioned instantaneous velocity at time t, for v_g
                3. v_g = (x - e) + (1 - 1 / cfg_scale) * (v_c - v_u), no_grad, Guided instantaneous velocity at time t, as target for training.
                4. u = fn(zr, r, t, cfg_scale, cond), need grad for u, not jvp, for computing compound velocity  -- from jvp(fn, zr, r, t, cfg_scale, cond)

            note:
                1. u's time_end t can be random (ie, r <= t <= 1) => controlled by inst_mask
                2. we need additionally compute v_c and v_u
                3. we additionally need to drop random cond when computing u.  Ie, (u_u = fn(zr, r, t=r, cfg_scale, none))
                   for dropped samples, their target is (x - e), otherwise v_g.
                   This is to make sure v_u makes sense.

            => we need explicit control of which sample should drop cond (ie, cond_drop_mask)

            steps:
                1. with torch_no_grad():
                       create v_c and v_u (either same batch or run twice) => compute v_g
                2. randomly select a few samples to drop cond => modify v_g' and cond'
                3. u, dudt = jvp(fn, (zr, r, t, cfg_scale, cond'), (v_c, 1, 0, 0, 0))
                3. V = u - (t - r) * stopgrad(dudt)
                4. loss = || V - v_g' ||^2
        """
        assert isinstance(self.velocity_estimator, dit_imf.MultiHeadFullSelfDiffusionTransformer)

        b, m, d = x.shape
        device = x.device

        assert self.imf_helper is not None

        # Build rope_coord_dict once: same model + coord across every velocity_estimator call below.
        rope_coord_dict = self.construct_rope_coords(
            x=x,
            num_cond_tokens=cond_tokens.shape[1] if cond_tokens is not None else 0,
        )
        rope_use_grad_checkpointing = self.optim_config.get("rope_use_grad_checkpointing", False)

        sdict = self.imf_helper.sample_r_xr_cfg(
            x=x,  # (b, m, d)
            device=device,
        )
        xr = sdict["xr"]  # (b, m, d)
        noise = sdict["noise"]  # (b, m, d)
        t_start = sdict["t_start"]  # (b,)   r
        t_end = sdict["t_end"]  # (b,)  t
        cfg_scale = sdict["cfg_scale"]  # (b,)
        cfg_start_time = sdict["cfg_start_time"]  # (b,)
        cfg_end_time = sdict["cfg_end_time"]  # (b,)
        inst_mask = sdict["inst_mask"]  # (b,) bool, true if it is flow matching

        # print(f"({self.global_rank}) t_start: {t_start}, t_end: {t_end}\n   noise: {noise[0, :3, :3]}", flush=True)

        with torch.no_grad():
            # get target instant velocity for flow-matching and mean flow (both under cfg_scale)
            sdict = self._imf_compute_inst_velocity_targets(
                xr=xr,
                vr=x - noise,  # (b, m, d)
                t_start=t_start,
                cfg_scale=cfg_scale,
                cfg_start_time=cfg_start_time,
                cfg_end_time=cfg_end_time,
                inst_mask=inst_mask,
                cond_tokens=cond_tokens,
            )
            v_target = sdict["v_target"]  # (b, m, d) target with and without cfg guidance (depending on cond_drop_mask)
            v_c_compound_target = sdict["v_c_compound_target"]  # (b, m, d) used for jvp
            cond_drop_mask = sdict["cond_drop_mask"]  # (b,) bool

            if self.imf_helper.time_instantaneous_ratio >= 0.9999:  # ((t_end - t_start).abs() < 1e-8).all() and self.:
                # flow matching only in the batch
                du_dt = None

            else:
                # our t=0 is noise and t=1 is data, and we parameterize u with start point
                dr = torch.ones_like(t_start)  # (b,)
                dt = torch.zeros_like(t_end)  # (b,)

                # jvp
                if self.imf_inst_v_mode == "modality_head":
                    assert self.velocity_estimator.num_modalities == 2

                    def u_fn(
                        x: torch.Tensor,  # (b, n, d)
                        r: torch.Tensor,  # (b,)
                        t: torch.Tensor,  # (b,)
                    ):
                        u_est, v_est = self.velocity_estimator(
                            tokens=x,  # (b, m, d)
                            t_start=r,  # (b,)
                            t_end=t,  # (b,)
                            cfg_scale=cfg_scale,  # (b,) not the clipped one
                            cfg_start_time=cfg_start_time,  # (b,)
                            cfg_end_time=cfg_end_time,  # (b,)
                            cond=cond_tokens,  # (b, n, d)  not dropped
                            cond_drop_mask=cond_drop_mask,  # (b,)
                            modality_idxs=None,  # avg velocity and velocity
                            attn_backend="math",  # "jvp_flash",
                            # ffn_use_grad_checkpointing=self.optim_config.get("ffn_use_grad_checkpointing", False),
                            rope_coord_tokens=rope_coord_dict.get("rope_coord_tokens"),
                            rope_coord_cond=rope_coord_dict.get("rope_coord_cond"),
                            rope_coord_t_start=rope_coord_dict.get("rope_coord_t_start"),
                            rope_coord_t_end=rope_coord_dict.get("rope_coord_t_end"),
                            rope_coord_t_delta=rope_coord_dict.get("rope_coord_t_delta"),
                            rope_coord_cfg_scale=rope_coord_dict.get("rope_coord_cfg_scale"),
                            rope_coord_cfg_start_time=rope_coord_dict.get("rope_coord_cfg_start_time"),
                            rope_coord_cfg_end_time=rope_coord_dict.get("rope_coord_cfg_end_time"),
                            rope_use_grad_checkpointing=rope_use_grad_checkpointing,
                        )  # (b, m, d), (b, m, d)
                        return u_est, v_est

                    # Different from original MeanFlow, we use predicted v in the jvp
                    u_jvp, du_dt, v = torch.func.jvp(
                        func=u_fn,
                        primals=(xr, t_start, t_end),
                        tangents=(v_c_compound_target.detach(), dr, dt),
                        has_aux=True,
                    )  # (b, m, d), (b, m, d)
                    del v
                    if not self.debug:
                        del u_jvp

                elif self.imf_inst_v_mode == "from_u":
                    assert self.velocity_estimator.num_modalities == 1

                    def u_fn(
                        x: torch.Tensor,  # (b, n, d)
                        r: torch.Tensor,  # (b,)
                        t: torch.Tensor,  # (b,)
                    ):
                        u_est = self.velocity_estimator(
                            tokens=x,  # (b, m, d)
                            t_start=r,  # (b,)
                            t_end=t,  # (b,)
                            cfg_scale=cfg_scale,  # (b,) not the clipped one
                            cfg_start_time=cfg_start_time,  # (b,)
                            cfg_end_time=cfg_end_time,  # (b,)
                            cond=cond_tokens,  # (b, n, d)  not dropped
                            cond_drop_mask=cond_drop_mask,  # (b,)
                            modality_idxs=None,  # avg velocity and velocity
                            attn_backend="math",  # "jvp_flash",
                            # ffn_use_grad_checkpointing=self.optim_config.get("ffn_use_grad_checkpointing", False),
                            rope_coord_tokens=rope_coord_dict.get("rope_coord_tokens"),
                            rope_coord_cond=rope_coord_dict.get("rope_coord_cond"),
                            rope_coord_t_start=rope_coord_dict.get("rope_coord_t_start"),
                            rope_coord_t_end=rope_coord_dict.get("rope_coord_t_end"),
                            rope_coord_t_delta=rope_coord_dict.get("rope_coord_t_delta"),
                            rope_coord_cfg_scale=rope_coord_dict.get("rope_coord_cfg_scale"),
                            rope_coord_cfg_start_time=rope_coord_dict.get("rope_coord_cfg_start_time"),
                            rope_coord_cfg_end_time=rope_coord_dict.get("rope_coord_cfg_end_time"),
                            rope_use_grad_checkpointing=rope_use_grad_checkpointing,
                        )[0]  # (b, m, d), (b, m, d)
                        return u_est

                    # Different from original MeanFlow, we use predicted v in the jvp
                    u_jvp, du_dt = torch.func.jvp(
                        func=u_fn,
                        primals=(xr, t_start, t_end),
                        tangents=(v_c_compound_target.detach(), dr, dt),
                        has_aux=False,
                    )  # (b, m, d), (b, m, d)
                    if not self.debug:
                        del u_jvp

                else:
                    raise NotImplementedError(self.imf_inst_v_mode)

        # recompute u and v
        if self.imf_inst_v_mode == "modality_head":
            u, v_head = self.velocity_estimator(
                tokens=xr,  # (b, m, d)
                t_start=t_start,  # (b,)
                t_end=t_end,  # (b,)
                cfg_scale=cfg_scale,  # (b,) not the clipped one
                cfg_start_time=cfg_start_time,  # (b,)
                cfg_end_time=cfg_end_time,  # (b,)
                cond=cond_tokens,  # (b, n, d)  not dropped
                cond_drop_mask=cond_drop_mask,  # (b,)
                modality_idxs=None,  # avg velocity and velocity
                attn_backend=None,  # "jvp_flash",
                # ffn_use_grad_checkpointing=self.optim_config.get("ffn_use_grad_checkpointing", False),
                rope_coord_tokens=rope_coord_dict.get("rope_coord_tokens"),
                rope_coord_cond=rope_coord_dict.get("rope_coord_cond"),
                rope_coord_t_start=rope_coord_dict.get("rope_coord_t_start"),
                rope_coord_t_end=rope_coord_dict.get("rope_coord_t_end"),
                rope_coord_t_delta=rope_coord_dict.get("rope_coord_t_delta"),
                rope_coord_cfg_scale=rope_coord_dict.get("rope_coord_cfg_scale"),
                rope_coord_cfg_start_time=rope_coord_dict.get("rope_coord_cfg_start_time"),
                rope_coord_cfg_end_time=rope_coord_dict.get("rope_coord_cfg_end_time"),
                rope_use_grad_checkpointing=rope_use_grad_checkpointing,
            )  # (b, m, d), (b, m, d)
        elif self.imf_inst_v_mode == "from_u":
            u = self.velocity_estimator(
                tokens=xr,  # (b, m, d)
                t_start=t_start,  # (b,)
                t_end=t_end,  # (b,)
                cfg_scale=cfg_scale,  # (b,) not the clipped one
                cfg_start_time=cfg_start_time,  # (b,)
                cfg_end_time=cfg_end_time,  # (b,)
                cond=cond_tokens,  # (b, n, d)  not dropped
                cond_drop_mask=cond_drop_mask,  # (b,)
                modality_idxs=None,  # avg velocity and velocity
                attn_backend=None,  # "jvp_flash",
                # ffn_use_grad_checkpointing=self.optim_config.get("ffn_use_grad_checkpointing", False),
                rope_coord_tokens=rope_coord_dict.get("rope_coord_tokens"),
                rope_coord_cond=rope_coord_dict.get("rope_coord_cond"),
                rope_coord_t_start=rope_coord_dict.get("rope_coord_t_start"),
                rope_coord_t_end=rope_coord_dict.get("rope_coord_t_end"),
                rope_coord_t_delta=rope_coord_dict.get("rope_coord_t_delta"),
                rope_coord_cfg_scale=rope_coord_dict.get("rope_coord_cfg_scale"),
                rope_coord_cfg_start_time=rope_coord_dict.get("rope_coord_cfg_start_time"),
                rope_coord_cfg_end_time=rope_coord_dict.get("rope_coord_cfg_end_time"),
                rope_use_grad_checkpointing=rope_use_grad_checkpointing,
            )[0]
            v_head = None
        else:
            raise NotImplementedError(self.imf_inst_v_mode)

        if self.debug:
            # Sanity check: with no stochastic layers (eg, DropPath, Dropout, drop cond),
            # both passes should produce near-identical outputs.
            # Large diffs indicate a bug.
            max_diff = (u - u_jvp).abs().max().item()
            assert max_diff < 0.1, (
                f"JVP and loss forward passes diverged (max diff {max_diff:.4f}). "
                f"Check for stochastic layers (e.g., DropPath, Dropout)."
            )

        # compound velocity V = u - (t - r) * stopgrad(dudt)
        if du_dt is not None:
            dt_dudt = (t_end.reshape(b, 1, 1) - t_start.reshape(b, 1, 1)) * du_dt.detach()  # (b, m, d)
            V = u - dt_dudt.detach()  # (b, m, d)
        else:
            V = u
            dt_dudt = None

        # adaptive loss.  Ref: Consistency models made easy https://arxiv.org/pdf/2406.14548
        def adp_wt_fn(loss):
            # loss = loss / (loss + eps)
            adp_wt = (loss + 1e-6).abs()  # (*,)
            return loss / adp_wt.detach()  # (*,)

        # improved MeanFlow objective is conceptually v-loss
        loss_u_raw = (
            torch.nn.functional.mse_loss(
                input=V,  # main difference between supervision of u and v
                target=v_target.detach(),
                reduction="none",
            )
            .reshape(b, -1)
            .mean(dim=-1)
        )  # (b,)
        if self.optim_config["use_apt_fn"]:
            loss_u = adp_wt_fn(loss_u_raw)  # (b,)
        else:
            loss_u = loss_u_raw

        loss = loss_u

        # auxiliary v-head loss
        if v_head is not None:
            loss_v_raw = (
                torch.nn.functional.mse_loss(
                    input=v_head,
                    target=v_target.detach(),  # use v_g because input has guidance
                    reduction="none",
                )
                .reshape(b, -1)
                .mean(dim=-1)
            )  # (b,)
            if self.optim_config["use_apt_fn"]:
                loss_v = adp_wt_fn(loss_v_raw)  # (b,)
            else:
                loss_v = loss_v_raw  # (b,)

            loss = loss + loss_v  # (b,)

        else:
            loss_v = None
            loss_v_raw = None

        loss = loss.mean()  # (,)

        if self.debug:
            assert loss.isfinite().all(), f"nan: {loss.isnan().any()}, inf: {loss.isinf().any()}"

        num_fm = inst_mask.sum()
        num_mf = b - num_fm

        return dict(
            loss=loss,  # (,)
            loss_u_raw=loss_u_raw.mean().item(),  # (,)
            loss_v_raw=loss_v_raw.mean().item() if loss_v_raw is not None else None,  # (,)
            loss_u_fm_raw=(loss_u_raw[inst_mask].sum() / num_fm.clamp(min=1)).item(),  # (,)
            loss_u_mf_raw=(loss_u_raw[~inst_mask].sum() / num_mf.clamp(min=1)).item(),  # (,)
            dudt_avg=du_dt.detach().mean().item() if du_dt is not None else None,  # (,)
            dudt_std=du_dt.detach().std().item() if du_dt is not None else None,
            dudt_max=du_dt.detach().max().item() if du_dt is not None else None,
            dudt_min=du_dt.detach().min().item() if du_dt is not None else None,
            dt_dudt_avg=dt_dudt.detach().mean().item() if dt_dudt is not None else None,  # (,)
            dt_dudt_std=dt_dudt.detach().std().item() if dt_dudt is not None else None,
            dt_dudt_max=dt_dudt.detach().max().item() if dt_dudt is not None else None,
            dt_dudt_min=dt_dudt.detach().min().item() if dt_dudt is not None else None,
        )

    def imf_compute_loss_v2(
        self,
        x: torch.Tensor,
        cond_tokens: torch.Tensor = None,
    ):
        """
        Compute the improved mean flow loss.

        Args:
            x:
                (b, m, d) normalized latent
            cond_tokens:
                (b, num_cond_tokens, dim_cond_token)
        Returns:
            loss:
                (,) mse loss on the velocity

        Algorithm:
            what we need to compute the loss
                1. v_c = fn(zr, r, t=r, cfg_scale, cond), no_grad, conditioned instantaneous velocity at time t, for both v_g and jvp computation.
                2. v_u = fn(zr, r, t=r, cfg_scale, none), no_grad, unconditioned instantaneous velocity at time t, for v_g
                3. v_g = (x - e) + (1 - 1 / cfg_scale) * (v_c - v_u), no_grad, Guided instantaneous velocity at time t, as target for training.
                4. u = fn(zr, r, t, cfg_scale, cond), need grad for u, not jvp, for computing compound velocity  -- from jvp(fn, zr, r, t, cfg_scale, cond)

            note:
                1. u's time_end t can be random (ie, r <= t <= 1) => controlled by inst_mask
                2. we need additionally compute v_c and v_u
                3. we additionally need to drop random cond when computing u.  Ie, (u_u = fn(zr, r, t=r, cfg_scale, none))
                   for dropped samples, their target is (x - e), otherwise v_g.
                   This is to make sure v_u makes sense.

            => we need explicit control of which sample should drop cond (ie, cond_drop_mask)

            steps:
                1. with torch_no_grad():
                       create v_c and v_u (either same batch or run twice) => compute v_g
                2. randomly select a few samples to drop cond => modify v_g' and cond'
                3. u, dudt = jvp(fn, (zr, r, t, cfg_scale, cond'), (v_c, 1, 0, 0, 0))
                3. V = u - (t - r) * stopgrad(dudt)
                4. loss = || V - v_g' ||^2
        """
        assert isinstance(self.velocity_estimator, dit_imf.MultiHeadFullSelfDiffusionTransformer)

        b, m, d = x.shape
        device = x.device

        assert self.imf_helper is not None

        # Build rope_coord_dict once: same model + coord across every velocity_estimator call below.
        rope_coord_dict = self.construct_rope_coords(
            x=x,
            num_cond_tokens=cond_tokens.shape[1] if cond_tokens is not None else 0,
        )
        rope_use_grad_checkpointing = self.optim_config.get("rope_use_grad_checkpointing", False)

        sdict = self.imf_helper.sample_r_xr_cfg(
            x=x,  # (b, m, d)
            device=device,
        )
        xr = sdict["xr"]  # (b, m, d)
        noise = sdict["noise"]  # (b, m, d)
        t_start = sdict["t_start"]  # (b,)   r
        t_end = sdict["t_end"]  # (b,)  t
        cfg_scale = sdict["cfg_scale"]  # (b,)
        cfg_start_time = sdict["cfg_start_time"]  # (b,)
        cfg_end_time = sdict["cfg_end_time"]  # (b,)
        inst_mask = sdict["inst_mask"]  # (b,) bool, true if it is flow matching

        # print(f"({self.global_rank}) t_start: {t_start}, t_end: {t_end}\n   noise: {noise[0, :3, :3]}", flush=True)

        with torch.no_grad():
            # get target instant velocity for flow-matching and mean flow (both under cfg_scale)
            sdict = self._imf_compute_inst_velocity_targets(
                xr=xr,
                vr=x - noise,  # (b, m, d)
                t_start=t_start,
                cfg_scale=cfg_scale,
                cfg_start_time=cfg_start_time,
                cfg_end_time=cfg_end_time,
                inst_mask=inst_mask,
                cond_tokens=cond_tokens,
            )
            v_target = sdict["v_target"]  # (b, m, d) target with and without cfg guidance (depending on cond_drop_mask)
            v_c_compound_target = sdict["v_c_compound_target"]  # (b, m, d) used for jvp
            cond_drop_mask = sdict["cond_drop_mask"]  # (b,) bool

        # our t=0 is noise and t=1 is data, and we parameterize u with start point
        dr = torch.ones_like(t_start)  # (b,)
        dt = torch.zeros_like(t_end)  # (b,)

        # jvp
        if self.imf_inst_v_mode == "modality_head":
            assert self.velocity_estimator.num_modalities == 2

            def u_fn(
                x: torch.Tensor,  # (b, n, d)
                r: torch.Tensor,  # (b,)
                t: torch.Tensor,  # (b,)
            ):
                u_est, v_est = self.velocity_estimator(
                    tokens=x,  # (b, m, d)
                    t_start=r,  # (b,)
                    t_end=t,  # (b,)
                    cfg_scale=cfg_scale,  # (b,) not the clipped one
                    cfg_start_time=cfg_start_time,  # (b,)
                    cfg_end_time=cfg_end_time,  # (b,)
                    cond=cond_tokens,  # (b, n, d)  not dropped
                    cond_drop_mask=cond_drop_mask,  # (b,)
                    modality_idxs=None,  # avg velocity and velocity
                    attn_backend=self.optim_config.get("jvp_attn_backend", "math"),  # see `jvp_attn_backend`
                    # ffn_use_grad_checkpointing=self.optim_config.get("ffn_use_grad_checkpointing", False),
                    rope_coord_tokens=rope_coord_dict.get("rope_coord_tokens"),
                    rope_coord_cond=rope_coord_dict.get("rope_coord_cond"),
                    rope_coord_t_start=rope_coord_dict.get("rope_coord_t_start"),
                    rope_coord_t_end=rope_coord_dict.get("rope_coord_t_end"),
                    rope_coord_t_delta=rope_coord_dict.get("rope_coord_t_delta"),
                    rope_coord_cfg_scale=rope_coord_dict.get("rope_coord_cfg_scale"),
                    rope_coord_cfg_start_time=rope_coord_dict.get("rope_coord_cfg_start_time"),
                    rope_coord_cfg_end_time=rope_coord_dict.get("rope_coord_cfg_end_time"),
                    rope_use_grad_checkpointing=rope_use_grad_checkpointing,
                )  # (b, m, d), (b, m, d)
                return u_est, v_est

            # Different from original MeanFlow, we use predicted v in the jvp
            u, du_dt, v_head = torch.func.jvp(
                func=u_fn,
                primals=(xr, t_start, t_end),
                tangents=(v_c_compound_target.detach(), dr, dt),
                has_aux=True,
            )  # (b, m, d), (b, m, d)

        elif self.imf_inst_v_mode == "from_u":
            assert self.velocity_estimator.num_modalities == 1

            def u_fn(
                x: torch.Tensor,  # (b, n, d)
                r: torch.Tensor,  # (b,)
                t: torch.Tensor,  # (b,)
            ):
                u_est = self.velocity_estimator(
                    tokens=x,  # (b, m, d)
                    t_start=r,  # (b,)
                    t_end=t,  # (b,)
                    cfg_scale=cfg_scale,  # (b,) not the clipped one
                    cfg_start_time=cfg_start_time,  # (b,)
                    cfg_end_time=cfg_end_time,  # (b,)
                    cond=cond_tokens,  # (b, n, d)  not dropped
                    cond_drop_mask=cond_drop_mask,  # (b,)
                    modality_idxs=None,  # avg velocity and velocity
                    attn_backend=self.optim_config.get("jvp_attn_backend", "math"),  # see `jvp_attn_backend`
                    # ffn_use_grad_checkpointing=self.optim_config.get("ffn_use_grad_checkpointing", False),
                    rope_coord_tokens=rope_coord_dict.get("rope_coord_tokens"),
                    rope_coord_cond=rope_coord_dict.get("rope_coord_cond"),
                    rope_coord_t_start=rope_coord_dict.get("rope_coord_t_start"),
                    rope_coord_t_end=rope_coord_dict.get("rope_coord_t_end"),
                    rope_coord_t_delta=rope_coord_dict.get("rope_coord_t_delta"),
                    rope_coord_cfg_scale=rope_coord_dict.get("rope_coord_cfg_scale"),
                    rope_coord_cfg_start_time=rope_coord_dict.get("rope_coord_cfg_start_time"),
                    rope_coord_cfg_end_time=rope_coord_dict.get("rope_coord_cfg_end_time"),
                    rope_use_grad_checkpointing=rope_use_grad_checkpointing,
                )[0]  # (b, m, d), (b, m, d)
                return u_est

            # Different from original MeanFlow, we use predicted v in the jvp
            u, du_dt = torch.func.jvp(
                func=u_fn,
                primals=(xr, t_start, t_end),
                tangents=(v_c_compound_target.detach(), dr, dt),
                has_aux=False,
            )  # (b, m, d), (b, m, d)
            v_head = None

        else:
            raise NotImplementedError(self.imf_inst_v_mode)

        # compound velocity V = u - (t - r) * stopgrad(dudt)
        dt_dudt = (t_end.reshape(b, 1, 1) - t_start.reshape(b, 1, 1)) * du_dt.detach()  # (b, m, d)
        V = u - dt_dudt.detach()  # (b, m, d)

        # adaptive loss.  Ref: Consistency models made easy https://arxiv.org/pdf/2406.14548
        def adp_wt_fn(loss):
            # loss = loss / (loss + eps)
            adp_wt = (loss + 1e-6).abs()  # (*,)
            return loss / adp_wt.detach()  # (*,)

        # improved MeanFlow objective is conceptually v-loss
        loss_u_raw = (
            torch.nn.functional.mse_loss(
                input=V,  # main difference between supervision of u and v
                target=v_target.detach(),
                reduction="none",
            )
            .reshape(b, -1)
            .mean(dim=-1)
        )  # (b,)
        if self.optim_config["use_apt_fn"]:
            loss_u = adp_wt_fn(loss_u_raw)  # (b,)
        else:
            loss_u = loss_u_raw

        loss = loss_u

        # auxiliary v-head loss
        if v_head is not None:
            loss_v_raw = (
                torch.nn.functional.mse_loss(
                    input=v_head,
                    target=v_target.detach(),  # use v_g because input has guidance
                    reduction="none",
                )
                .reshape(b, -1)
                .mean(dim=-1)
            )  # (b,)
            if self.optim_config["use_apt_fn"]:
                loss_v = adp_wt_fn(loss_v_raw)  # (b,)
            else:
                loss_v = loss_v_raw  # (b,)

            loss = loss + loss_v  # (b,)

        else:
            loss_v = None
            loss_v_raw = None

        loss = loss.mean()  # (,)

        if self.debug:
            assert loss.isfinite().all(), f"nan: {loss.isnan().any()}, inf: {loss.isinf().any()}"

        num_fm = inst_mask.sum()
        num_mf = b - num_fm

        return dict(
            loss=loss,  # (,)
            loss_u_raw=loss_u_raw.mean().item(),  # (,)
            loss_v_raw=loss_v_raw.mean().item() if loss_v_raw is not None else None,  # (,)
            loss_u_fm_raw=(loss_u_raw[inst_mask].sum() / num_fm.clamp(min=1)).item(),  # (,)
            loss_u_mf_raw=(loss_u_raw[~inst_mask].sum() / num_mf.clamp(min=1)).item(),  # (,)
            dudt_avg=du_dt.detach().mean().item() if du_dt is not None else None,  # (,)
            dudt_std=du_dt.detach().std().item() if du_dt is not None else None,
            dudt_max=du_dt.detach().max().item() if du_dt is not None else None,
            dudt_min=du_dt.detach().min().item() if du_dt is not None else None,
            dt_dudt_avg=dt_dudt.detach().mean().item() if dt_dudt is not None else None,  # (,)
            dt_dudt_std=dt_dudt.detach().std().item() if dt_dudt is not None else None,
            dt_dudt_max=dt_dudt.detach().max().item() if dt_dudt is not None else None,
            dt_dudt_min=dt_dudt.detach().min().item() if dt_dudt is not None else None,
        )

    def _imf_compute_inst_velocity_targets(
        self,
        xr: torch.Tensor,  # (b, m, d)
        vr: torch.Tensor,  # (b, m, d), ie, x - noise
        t_start: torch.Tensor,  # (b,)
        cfg_scale: torch.Tensor,  # (b,)
        cfg_start_time: torch.Tensor,  # (b,)
        cfg_end_time: torch.Tensor,  # (b,)
        inst_mask: torch.Tensor,  # (b,)
        cond_tokens: torch.Tensor = None,  # (b, n, d)
    ):
        """
        Computes the target instant velocity used during training.
        1. v_g_inst:  instant velocity for flow-matching (under cfg_scale)
        2. v_g_compound: compound velocity to supervise integrated velocity (so need to account for cfg_clip)

        Returns:
            v_target:
                (b, m, d) target. some with cfg guidance and some without (depending on cond_drop_mask)
            v_c_inst_target:
                (b, m, d) used for jvp
            cond_drop_mask:
                (b,) bool where cond is dropped in v_target
        """

        b, m, d = xr.shape

        # check if cfg is needed
        if (
            cfg_scale is None
            or not self.imf_helper.use_cfg
            or ((cfg_scale - torch.ones_like(cfg_scale)).abs() < 1e-6).all()
        ):
            use_cfg = False
        else:
            use_cfg = True

        if self.imf_inst_v_target == "itself":
            if use_cfg:
                # we combine the following along batch dimension
                # get target instant velocity for flow-matching (under cfg_scale)
                # 1. v_c = fn(zr, r, t=r, cfg_scale, cond), no_grad, conditioned instantaneous velocity at time t, for both v_g and jvp computation.
                # 2. v_u = fn(zr, r, t=r, cfg_scale, none), no_grad, unconditioned instantaneous velocity at time t, for v_g
                # target for compound velocity
                # 3. v_c = fn(zr, r, t=r, cfg_scale_clipped_by_cfg_start_end_times, cond)

                # flow matching does not need to clip cfg, integrated flow needs to clip cfg
                if cfg_start_time is not None and cfg_end_time is not None:
                    cfg_scale_clipped = torch.where(
                        (t_start >= cfg_start_time) & (t_start <= cfg_end_time),  # (b,)
                        cfg_scale,  # (b,)
                        1,
                    )
                else:
                    cfg_scale_clipped = cfg_scale

                _trues = torch.ones(b, dtype=torch.bool, device=xr.device)  # (b,)
                _falses = torch.zeros(b, dtype=torch.bool, device=xr.device)  # (b,)

                all_v = self.imf_compute_inst_velocity(
                    xr=torch.cat([xr, xr, xr], dim=0),  # (b, m, d)
                    t_start=torch.cat([t_start, t_start, t_start], dim=0),  # (b,)
                    cfg_scale=torch.cat([cfg_scale, torch.ones_like(cfg_scale), cfg_scale_clipped], dim=0),  # (b,)
                    cond_tokens=torch.cat([cond_tokens, cond_tokens, cond_tokens], dim=0),  # (b,),
                    cond_drop_mask=torch.cat([_falses, _trues, _falses], dim=0),  # (3b,)
                )

                v_c_inst_target = all_v[:b]  # (b, m, d)
                v_u_inst_target = all_v[b : 2 * b]  # (b, m, d)
                v_c_compound_target = all_v[2 * b :]  # (b, m, d)

                # v_g_inst = (x - e) + (1 - 1 / cfg_scale) * (v_c - v_u), no_grad, Guided instantaneous velocity at time t, as target for training.
                v_g_inst = vr + (1 - 1 / torch.clamp(cfg_scale.reshape(b, 1, 1), min=1)) * (
                    v_c_inst_target - v_u_inst_target
                )  # (b, m, d)

                # v_g_mf = target velocity for meanflow with guidance
                v_g_mf = vr + (1 - 1 / torch.clamp(cfg_scale_clipped.reshape(b, 1, 1), min=1)) * (
                    v_c_compound_target - v_u_inst_target
                )  # (b, m, d)

                # merge guidance for inst velocity and integrated velocity
                v_g = torch.where(inst_mask.reshape(b, 1, 1), v_g_inst, v_g_mf)  # (b, m, d)

                # randomly drop cond for a few samples to train v_u_inst
                # the cond-dropped sample's target is simply vr, regardless of flow matching or mean flow
                cond_drop_prob = self.optim_config["imf_cond_drop_prob"]  # 0.1
                cond_drop_mask = torch.rand(b, device=self.device) < cond_drop_prob  # (b,)
                v_target = torch.where(cond_drop_mask.reshape(b, 1, 1), vr, v_g)  # (b, m, d)

            else:
                v_c_compound_target = self.imf_compute_inst_velocity(
                    xr=xr,  # (b, m, d)
                    t_start=t_start,  # (b,)
                    cfg_scale=cfg_scale,  # (b,)
                    cond_tokens=cond_tokens,  # (b,),
                    cond_drop_mask=None,  # (3b,)
                )  # (b, m, d)

                # randomly drop cond for a few samples to train v_u_inst
                # the cond-dropped sample's target is simply vr, regardless of flow matching or mean flow
                # cond_drop_prob = self.optim_config["imf_cond_drop_prob"]  # 0.1
                # cond_drop_mask = torch.rand(b, device=self.device) < cond_drop_prob  # (b,)

                cond_drop_mask = None
                v_target = vr  # (b, m, d)

        elif self.imf_inst_v_target == "pretrained_dit":
            if use_cfg:
                v_target = self.pretrained_generator.velocity_estimator.forward_with_cfg_mode2(
                    tokens=xr,  # (b, m, d)
                    t=t_start,  # (b,)
                    cond=cond_tokens,  # (b,)  # no dropped
                    structural_attn_dicts=None,
                    cfg_scale=cfg_scale,
                )  # (b, m, d) conditioned + cfg
                v_c_compound_target = v_target
                cond_drop_mask = None

            else:
                v_target = self.pretrained_generator.velocity_estimator(
                    tokens=xr,  # (b, m, d)
                    t=t_start,  # (b,)
                    cond=cond_tokens,  # (b,)  # no dropped
                    structural_attn_dicts=None,
                )  # (b, m, d) conditioned
                v_c_compound_target = v_target
                cond_drop_mask = None

        else:
            raise NotImplementedError

        return dict(
            v_target=v_target,  # (b, m, d) target with cfg guidance
            v_c_compound_target=v_c_compound_target,  # (b, m, d) used for jvp
            cond_drop_mask=cond_drop_mask,  # (b,) bool or None
        )

    def imf_compute_inst_velocity(
        self,
        xr: torch.Tensor,  # (b, m, d)
        t_start: torch.Tensor,  # (b,)
        cfg_scale: T.Union[torch.Tensor, float],  # (b,)
        cond_tokens: torch.Tensor,  # (b, n, d)
        cond_drop_mask: torch.Tensor = None,  # (b,) bool
        use_ema: bool = False,
        ffn_use_grad_checkpointing: T.Union[bool, int] = False,
    ):
        """
        Computes the instant velocity.

        The IMF head is a MEAN-velocity predictor over ``[t_start, t_end]``; passing
        ``t_end = t_start`` collapses that interval to a point, which is what makes the
        same network usable as an instantaneous-velocity estimator.

        Args:
            xr: Noisy latent at time t_start. (b, m, d)
            t_start: Observation time. (b,)
            cfg_scale:
                Guidance scale, (b,). A python scalar is broadcast to (b,) for callers
                (e.g. the DMD score denoisers) that carry one guidance value per call.
            cond_tokens: Conditioning tokens. (b, n, d)
            cond_drop_mask: If True, drop conditioning for that sample. (b,)
            use_ema: If True, use EMA model weights.
            ffn_use_grad_checkpointing:
                bool or every-n-layers int. Recompute each block's FFN in backward to
                save activation memory. Inert under ``no_grad`` (no backward to trade
                against), so read-only callers can leave it False.
        Returns:
            v: Instantaneous velocity. (b, m, d)
        """
        assert isinstance(self.velocity_estimator, dit_imf.MultiHeadFullSelfDiffusionTransformer)
        model = self.velocity_estimator_ema.module if use_ema else self.velocity_estimator

        if isinstance(cfg_scale, (int, float)):
            cfg_scale = torch.ones(xr.size(0), device=xr.device) * cfg_scale  # (b,)

        rope_coord_dict = self.construct_rope_coords(
            x=xr,
            num_cond_tokens=cond_tokens.shape[1] if cond_tokens is not None else 0,
        )
        rope_use_grad_checkpointing = self.optim_config.get("rope_use_grad_checkpointing", False)

        if self.imf_inst_v_mode == "modality_head":
            assert self.velocity_estimator.num_modalities == 2

            v = model(
                tokens=xr,  # (b, m, d)
                t_start=t_start,  # (b,)
                t_end=t_start,  # (b,)
                cfg_scale=cfg_scale,  # (b,) clipped
                cfg_start_time=torch.zeros_like(cfg_scale),  # (b,) we want the exact cfg_scale
                cfg_end_time=torch.ones_like(cfg_scale),  # (b,) we want the exact cfg_scale
                cond=cond_tokens,  # (b, n, d)
                cond_drop_mask=cond_drop_mask,
                modality_idxs=[1],  # velocity head only
                attn_backend=None,  # faster
                rope_coord_tokens=rope_coord_dict.get("rope_coord_tokens"),
                rope_coord_cond=rope_coord_dict.get("rope_coord_cond"),
                rope_coord_t_start=rope_coord_dict.get("rope_coord_t_start"),
                rope_coord_t_end=rope_coord_dict.get("rope_coord_t_end"),
                rope_coord_t_delta=rope_coord_dict.get("rope_coord_t_delta"),
                rope_coord_cfg_scale=rope_coord_dict.get("rope_coord_cfg_scale"),
                rope_coord_cfg_start_time=rope_coord_dict.get("rope_coord_cfg_start_time"),
                rope_coord_cfg_end_time=rope_coord_dict.get("rope_coord_cfg_end_time"),
                rope_use_grad_checkpointing=rope_use_grad_checkpointing,
                ffn_use_grad_checkpointing=ffn_use_grad_checkpointing,
            )[0]

        elif self.imf_inst_v_mode == "from_u":
            v = model(
                tokens=xr,  # (b, m, d)
                t_start=t_start,  # (b,)
                t_end=t_start,  # (b,)
                cfg_scale=cfg_scale,  # (b,) clipped
                cfg_start_time=torch.zeros_like(cfg_scale),  # (b,) we want the exact cfg_scale
                cfg_end_time=torch.ones_like(cfg_scale),  # (b,) we want the exact cfg_scale
                cond=cond_tokens,  # (b, n, d)
                cond_drop_mask=cond_drop_mask,
                modality_idxs=[0],  # velocity head only
                attn_backend=None,  # faster
                rope_coord_tokens=rope_coord_dict.get("rope_coord_tokens"),
                rope_coord_cond=rope_coord_dict.get("rope_coord_cond"),
                rope_coord_t_start=rope_coord_dict.get("rope_coord_t_start"),
                rope_coord_t_end=rope_coord_dict.get("rope_coord_t_end"),
                rope_coord_t_delta=rope_coord_dict.get("rope_coord_t_delta"),
                rope_coord_cfg_scale=rope_coord_dict.get("rope_coord_cfg_scale"),
                rope_coord_cfg_start_time=rope_coord_dict.get("rope_coord_cfg_start_time"),
                rope_coord_cfg_end_time=rope_coord_dict.get("rope_coord_cfg_end_time"),
                rope_use_grad_checkpointing=rope_use_grad_checkpointing,
                ffn_use_grad_checkpointing=ffn_use_grad_checkpointing,
            )[0]

        else:
            raise NotImplementedError(self.imf_inst_v_mode)

        return v  # (b, m, d)

    def imf_compute_velocity_loss(
        self,
        x: torch.Tensor,
        cfg_scale: T.Union[torch.Tensor, float],  # (b,)
        cond_tokens: torch.Tensor = None,
        ffn_use_grad_checkpointing: T.Union[bool, int] = False,
    ) -> T.Dict[str, T.Any]:
        """
        Flow-matching velocity loss against an IMF network.

        The IMF counterpart of ``compute_velocity_loss``: same linear path, same
        ``t`` distribution, same mean-reduced MSE on the velocity -- only the network
        call differs, because the IMF head predicts a MEAN velocity and has to be
        queried with ``t_end = t_start`` to act as an instantaneous one. Keeping the
        two losses in the same parameterization is what lets DMD fit an IMF score net
        and then read it back through ``x1_from_velocity``.

        Args:
            x:
                (b, m, d), the data to fit (for DMD, the student's own samples).
            cfg_scale:
                (b,) or a python scalar, broadcast to (b,). Guidance enters an IMF
                model as conditioning rather than a doubled batch. Must match what
                the score net is later QUERIED with, or it is read off-distribution.
            cond_tokens:
                (b, num_cond_tokens, dim_cond_token) or None
            ffn_use_grad_checkpointing:
                bool or every-n-layers int. Recompute each block's FFN in backward to
                save activation memory.

        Returns:
            loss:
                (,) mse loss on the velocity
            est_ut:
                (b, m, d) estimated velocity
            t:
                (b,) sampled t [0, 1]
        """

        b, m, d = x.shape
        device = x.device

        # get a supported cfg_scale
        if isinstance(cfg_scale, (float, int)):
            cfg_scale = torch.ones(b, device=device) * cfg_scale  # (b,)

        # still use the linear path
        # construct decoder input and gt decoder output
        # sample t
        t_flow = torch.rand(b, device=device) * (1 - 2 * self.t_eps) + self.t_eps  # (b,)

        # sample noise (we choose to use standard gaussian)
        x0 = torch.randn_like(x)  # (b, num_flow_points, d)
        xt, ut_gt = self.path.compute_xt_ut(t=t_flow, x0=x0, x1=x)  # (b, num_flow_points, d)

        if self.debug:
            assert t_flow.isfinite().all(), f"nan: {t_flow.isnan().any()}, inf: {t_flow.isinf().any()}"
            assert xt.isfinite().all(), f"nan: {xt.isnan().any()}, inf: {xt.isinf().any()}"
            assert ut_gt.isfinite().all(), f"nan: {ut_gt.isnan().any()}, inf: {ut_gt.isinf().any()}"

        # estimate velocity
        est_ut = self.imf_compute_inst_velocity(
            xr=xt,
            t_start=t_flow,  # (b,)
            cfg_scale=cfg_scale,  # (b,)
            cond_tokens=cond_tokens,  # (b, num_cond_tokens, dim_cond_token)
            cond_drop_mask=None,
            use_ema=False,
            ffn_use_grad_checkpointing=ffn_use_grad_checkpointing,
        )  # (b, m, d)

        if self.debug:
            assert est_ut.isfinite().all(), f"nan: {est_ut.isnan().any()}, inf: {est_ut.isinf().any()}"

        # compute velocity loss for xyz_w
        loss = F.mse_loss(input=est_ut, target=ut_gt, reduction="mean")  # (,)

        if self.debug:
            assert loss.isfinite().all(), f"nan: {loss.isnan().any()}, inf: {loss.isinf().any()}"

        return dict(
            loss=loss,  # (,)
            est_ut=est_ut,  # (b, m, d)
            t=t_flow,  # (b,)
        )

    def tvm_compute_loss(
        self,
        x: torch.Tensor,
        cond_tokens: torch.Tensor = None,
    ):
        """

        Args:
            x:
            cond_tokens:

        Returns:


        Algorithm:
            Sample (e, c, x) ∼ p0(x, c)p1(e)
            Randomly drop c with prob. 10%
            Sample (t, s, w) ∼ p(t, s)p(w)
            // optionally sample s′ ∼ p(s′) for the second loss term.
            xt ← (1 − t)e + t * x
            xs ← (1 − s)e + s * x
            // optionally set xs′ ← (1 − s′)e + s′x
            vs ← x − e
            // optionally set vs′ ← x − e.
            θ ← optimizer step by minimizing LTVM(θ) // see Eq. (15) // optionally use s′ and xs′ for the second loss
            θ∗ ← EMA update with rate λ∗
            θ∗∗ ← EMA update with rate λ∗∗
        """

        b, m, d = x.shape
        device = x.device

        assert self.imf_helper is not None
        assert self.velocity_estimator_ema_target is not None

        sdict = self.imf_helper.sample_r_xr_cfg(
            x=x,  # (b, m, d)
            device=device,
        )
        xr = sdict["xr"]  # (b, m, d)
        noise = sdict["noise"]  # (b, m, d)
        t_start = sdict["t_start"]  # (b,) r
        t_end = sdict["t_end"]  # (b,)  t
        cfg_scale = sdict["cfg_scale"]  # (b,)
        cfg_start_time = sdict["cfg_start_time"]  # (b,)
        cfg_end_time = sdict["cfg_end_time"]  # (b,)
        inst_mask = sdict["inst_mask"]  # (b,) bool, true if it is flow matching

        # make t_end - t_start > t_eps
        t_end = torch.clamp(t_end, min=t_start + self.optim_config["tvm_min_delta_t"])

        ts = torch.rand(b, device=device)  # (b,)
        xs = (1 - ts.reshape(b, 1, 1)) * noise + ts.reshape(b, 1, 1) * x  # (b, m, d)

        # print(f"({self.global_rank}) t_start: {t_start}, t_end: {t_end}\n   noise: {noise[0, :3, :3]}", flush=True)

        # compute df_ds with jvp
        odict = self.tvm_get_dfds(
            xr=xr,
            t_start=t_start,
            t_end=t_end,
            cond=cond_tokens,
            cond_drop_mask=None,
        )
        est_xt = odict["est_xt"]  # (b, m, d)
        dfds = odict["df_ds"]  # (b, m, d)  estimated inst velocity at t_end
        du_dt = odict["du_ds"].detach()
        dt_dudt = (t_end - t_start).reshape(b, 1, 1) * du_dt

        # compute the target inst velocity at t_end
        with torch.no_grad():
            vt_inst_target = self.tvm_compute_inst_velocity(
                model_type="ema_target",
                x=est_xt.detach(),  # (b, m, d)
                t=t_end,
                cond_tokens=cond_tokens,
                cond_drop_mask=None,
                cfg_scale=None,  # not implemented yet
            )

        # compute est_v_inst
        est_vs_inst = self.tvm_compute_inst_velocity(
            model_type="raw",
            x=xs,  # (b, m, d)
            t=ts,
            cond_tokens=cond_tokens,
            cond_drop_mask=None,
            cfg_scale=None,  # not implemented yet
        )

        # cfg_scale not implemented
        vs_target = x - noise  # (b, m, d)

        # compute loss
        loss_terminal = torch.nn.functional.mse_loss(
            input=dfds,
            target=vt_inst_target.detach(),
            reduction="mean",
        )  # (,)

        loss_fm = torch.nn.functional.mse_loss(
            input=est_vs_inst,
            target=vs_target,
            reduction="mean",
        )  # (,)

        loss = loss_terminal + loss_fm  # (,)

        return dict(
            loss=loss,  # (,)
            loss_terminal=loss_terminal.item(),  # (,)
            loss_fm=loss_fm.item(),  # (,)
            dudt_avg=du_dt.detach().mean().item() if du_dt is not None else None,  # (,)
            dudt_std=du_dt.detach().std().item() if du_dt is not None else None,
            dudt_max=du_dt.detach().max().item() if du_dt is not None else None,
            dudt_min=du_dt.detach().min().item() if du_dt is not None else None,
            dt_dudt_avg=dt_dudt.detach().mean().item() if dt_dudt is not None else None,  # (,)
            dt_dudt_std=dt_dudt.detach().std().item() if dt_dudt is not None else None,
            dt_dudt_max=dt_dudt.detach().max().item() if dt_dudt is not None else None,
            dt_dudt_min=dt_dudt.detach().min().item() if dt_dudt is not None else None,
        )

    def tvm_get_dfds(
        self,
        xr: torch.Tensor,  # (b, m, d)
        t_start: torch.Tensor,  # (b,)
        t_end: torch.Tensor,  # (b,)
        cond: torch.Tensor,  # (b, n, d)
        cond_drop_mask: torch.Tensor = None,  # (b,) bool
    ):
        """
        Compute the jvp of (t_end - t_start) * u(xr, t_start, t_end).
        s: t_end
        """

        if self.velocity_estimator.num_modalities == 1:

            def u_fn(
                x: torch.Tensor,  # (b, n, d)
                r: torch.Tensor,  # (b,)
                t: torch.Tensor,  # (b,)
            ):
                u_est = self.velocity_estimator(
                    tokens=x,  # (b, m, d)
                    t_start=r,  # (b,)
                    t_end=t,  # (b,)
                    cfg_scale=None,  # (b,) not the clipped one
                    cfg_start_time=None,  # (b,)
                    cfg_end_time=None,  # (b,)
                    cond=cond,  # (b, n, d)  not dropped
                    cond_drop_mask=cond_drop_mask,  # (b,)
                    modality_idxs=None,  # avg velocity and velocity
                    attn_backend=self.optim_config.get("jvp_attn_backend", "math"),  # see `jvp_attn_backend`
                )[0]  # (b, m, d)
                return u_est
        elif self.velocity_estimator.num_modalities == 2:
            # first head is the trajectory head
            def u_fn(
                x: torch.Tensor,  # (b, n, d)
                r: torch.Tensor,  # (b,)
                t: torch.Tensor,  # (b,)
            ):
                u_est = self.velocity_estimator(
                    tokens=x,  # (b, m, d)
                    t_start=r,  # (b,)
                    t_end=t,  # (b,)
                    cfg_scale=None,  # (b,) not the clipped one
                    cfg_start_time=None,  # (b,)
                    cfg_end_time=None,  # (b,)
                    cond=cond,  # (b, n, d)  not dropped
                    cond_drop_mask=cond_drop_mask,  # (b,)
                    modality_idxs=[0],  # avg velocity and velocity
                    attn_backend=self.optim_config.get("jvp_attn_backend", "math"),  # see `jvp_attn_backend`
                )[0]  # (b, m, d)
                return u_est
        else:
            raise NotImplementedError

        # Different from original MeanFlow, we use predicted v in the jvp
        u_jvp, du_ds = torch.func.jvp(
            func=u_fn,
            primals=(xr, t_start, t_end),
            tangents=(torch.zeros_like(xr), torch.zeros_like(t_start), torch.ones_like(t_end)),
            has_aux=False,
        )  # (b, m, d), (b, m, d)

        est_xt = xr + (t_end - t_start) * u_jvp  # (b, m, d)  where the trajectory at t_end is
        df_ds = u_jvp + (t_end - t_start) * du_ds  # (b, m, d)

        return dict(
            est_xt=est_xt,  # (b, m, d)
            df_ds=df_ds,  # (b, m, d)
            du_ds=du_ds,  # (b, m, d)
        )

    def tvm_compute_inst_velocity(
        self,
        model_type: str,  # "raw" "ema" "ema_target"
        x: torch.Tensor,  # (b, m, d)
        t: torch.Tensor,  # (b,)
        cond_tokens: torch.Tensor,  # (b, n, d)
        cond_drop_mask: torch.Tensor = None,  # (b,) bool
        cfg_scale: torch.Tensor = None,  # (b,)
    ):
        """
        Computes the instant velocity.

        Args:
            xr: Noisy latent at time t_start. (b, m, d)
            t_start: Observation time. (b,)
            cfg_scale: Guidance scale. (b,)
            cond_tokens: Conditioning tokens. (b, n, d)
            cond_drop_mask: If True, drop conditioning for that sample. (b,)
            use_ema: If True, use EMA model weights.

        Returns:
            v: Instantaneous velocity. (b, m, d)
        """
        if model_type == "raw":
            model = self.velocity_estimator
        elif model_type == "ema":
            model = self.velocity_estimator_ema.module
        elif model_type == "ema_target":
            model = self.velocity_estimator_ema_target.module
        else:
            raise NotImplementedError(model_type)

        if self.velocity_estimator.num_modalities == 1:
            v = model(
                tokens=x,  # (b, m, d)
                t_start=t,  # (b,)
                t_end=t,  # (b,)
                cfg_scale=cfg_scale,  # (b,) clipped
                cfg_start_time=torch.zeros_like(cfg_scale)
                if cfg_scale is not None
                else None,  # (b,) we want the exact cfg_scale
                cfg_end_time=torch.ones_like(cfg_scale)
                if cfg_scale is not None
                else None,  # (b,) we want the exact cfg_scale
                cond=cond_tokens,  # (b, n, d)
                cond_drop_mask=cond_drop_mask,
                modality_idxs=[0],  # velocity head only
                attn_backend=None,  # faster
            )[0]
        elif self.velocity_estimator.num_modalities == 2:
            # first head is the trajectory, second head is the velocity
            v = model(
                tokens=x,  # (b, m, d)
                t_start=t,  # (b,)
                t_end=t,  # (b,)
                cfg_scale=cfg_scale,  # (b,) clipped
                cfg_start_time=torch.zeros_like(cfg_scale)
                if cfg_scale is not None
                else None,  # (b,) we want the exact cfg_scale
                cfg_end_time=torch.ones_like(cfg_scale)
                if cfg_scale is not None
                else None,  # (b,) we want the exact cfg_scale
                cond=cond_tokens,  # (b, n, d)
                cond_drop_mask=cond_drop_mask,
                modality_idxs=[1],  # velocity head only
                attn_backend=None,  # faster
            )[0]
        else:
            raise NotImplementedError

        return v  # (b, m, d)

    def af_compute_loss(
        self,
        x: torch.Tensor,
        cond_tokens: torch.Tensor = None,
    ):
        """
        MeanFlow ("af") training loss: the average-velocity target needs du/dt, a forward-mode JVP
        through the whole transformer (`torch.func.jvp`).

        The attention backend used inside that JVP is `optim_config.jvp_attn_backend`:
          * "math" (default): PyTorch SDPA's math kernel, which torch.func differentiates in forward
            mode. Exact, but materializes the attention matrix (memory O(n^2) per head).
          * "jvp_flash": the `jvp_flash_attention` package (MIT), a fused kernel with a JVP rule.
        The released MeanFlow teacher was trained with a Triton JVP flash-attention kernel that is not
        part of this release; "math" computes the same quantity, more slowly.

        Args:
            x:
                (b, m, d), Clean latent tokens.
            cond_tokens:
                (b, n, d), Conditioning tokens, or None.
        Returns:
            dict with `loss` (scalar to backpropagate) and scalar logs (`loss_u_*`, `alpha`, du/dt stats).
        """
        assert isinstance(self.velocity_estimator, dit_imf.MultiHeadFullSelfDiffusionTransformer)
        assert self.velocity_estimator.num_modalities == 1, f"not implemented yet"

        b, m, d = x.shape
        device = x.device

        assert self.imf_helper is not None

        # Build rope_coord_dict once: same model + coord across every velocity_estimator call below.
        if self.rope_coord_mode == "none":
            rope_coord_dict = dict()
        else:
            rope_coord_dict = self.construct_rope_coords(
                x=x,
                num_cond_tokens=cond_tokens.shape[1] if cond_tokens is not None else 0,
            )

        sdict = self.imf_helper.sample_r_xr_cfg(
            x=x,  # (b, m, d)
            device=device,
        )
        xr = sdict["xr"]  # (b, m, d)
        noise = sdict["noise"]  # (b, m, d)
        t_start = sdict["t_start"]  # (b,) r
        t_end = sdict["t_end"]  # (b,)  t
        cfg_scale = sdict["cfg_scale"]  # (b,)
        cfg_start_time = sdict["cfg_start_time"]  # (b,)
        cfg_end_time = sdict["cfg_end_time"]  # (b,)
        inst_mask = sdict["inst_mask"]  # (b,) bool, true if it is flow matching

        v = x - noise

        # sample alpha
        alpha = self.imf_helper.compute_alpha(global_step=self.global_step)  # float
        # t_mid = alpha * t_start + (1 - alpha) * t_end  # alpha=1, t_mid=t_start (fm), alpha=0, t_mid=t_end
        t_mid = (1 - alpha) * t_start + alpha * t_end  # goes from t_end to t_start (larger interpolate)

        # print(f"({self.global_rank}) global_step: {self.global_step}, alpha: {alpha}, af_ks: {self.imf_helper.af_ks}, af_ke: {self.imf_helper.af_ke}, af_gamme: {self.imf_helper.af_gamma}, t_mid: {t_mid}")

        dt_dudt = None
        du_dt = None

        af_min_mf_start = self.imf_helper.af_min_mf_start

        if alpha > 1 - self.imf_helper.af_eps:
            alpha_mode = "flow_matching"
            # flow matching
            u = self.velocity_estimator(
                tokens=xr,  # (b, m, d)
                t_start=t_start,  # (b,)
                t_end=t_end,  # (b,)
                cfg_scale=cfg_scale,  # (b,) not the clipped one
                cfg_start_time=cfg_start_time,  # (b,)
                cfg_end_time=cfg_end_time,  # (b,)
                cond=cond_tokens,  # (b, n, d)  not dropped
                cond_drop_mask=None,  # (b,)
                modality_idxs=[0],  # avg velocity and velocity
                attn_backend=None,  # "jvp_flash",
                # ffn_use_grad_checkpointing=self.optim_config.get("ffn_use_grad_checkpointing", False),
                rope_coord_tokens=rope_coord_dict.get("rope_coord_tokens"),
                rope_coord_cond=rope_coord_dict.get("rope_coord_cond"),
                rope_coord_t_start=rope_coord_dict.get("rope_coord_t_start"),
                rope_coord_t_end=rope_coord_dict.get("rope_coord_t_end"),
                rope_coord_t_delta=rope_coord_dict.get("rope_coord_t_delta"),
                rope_coord_cfg_scale=rope_coord_dict.get("rope_coord_cfg_scale"),
                rope_coord_cfg_start_time=rope_coord_dict.get("rope_coord_cfg_start_time"),
                rope_coord_cfg_end_time=rope_coord_dict.get("rope_coord_cfg_end_time"),
                rope_use_grad_checkpointing=self.optim_config.get("rope_use_grad_checkpointing", False),
            )[0]
            u_target = v

        elif (self.imf_helper.af_eps < alpha < 1 - self.imf_helper.af_eps) or (
            af_min_mf_start is not None and self.global_step < af_min_mf_start
        ):
            alpha_mode = "consistency"
            # consistency
            u = self.velocity_estimator(
                tokens=xr,  # (b, m, d)
                t_start=t_start,  # (b,)
                t_end=t_end,  # (b,)
                cfg_scale=cfg_scale,  # (b,) not the clipped one
                cfg_start_time=cfg_start_time,  # (b,)
                cfg_end_time=cfg_end_time,  # (b,)
                cond=cond_tokens,  # (b, n, d)  not dropped
                cond_drop_mask=None,  # (b,)
                modality_idxs=[0],  # avg velocity and velocity
                attn_backend=None,  # "jvp_flash",
                # ffn_use_grad_checkpointing=self.optim_config.get("ffn_use_grad_checkpointing", False),
                rope_coord_tokens=rope_coord_dict.get("rope_coord_tokens"),
                rope_coord_cond=rope_coord_dict.get("rope_coord_cond"),
                rope_coord_t_start=rope_coord_dict.get("rope_coord_t_start"),
                rope_coord_t_end=rope_coord_dict.get("rope_coord_t_end"),
                rope_coord_t_delta=rope_coord_dict.get("rope_coord_t_delta"),
                rope_coord_cfg_scale=rope_coord_dict.get("rope_coord_cfg_scale"),
                rope_coord_cfg_start_time=rope_coord_dict.get("rope_coord_cfg_start_time"),
                rope_coord_cfg_end_time=rope_coord_dict.get("rope_coord_cfg_end_time"),
                rope_use_grad_checkpointing=self.optim_config.get("rope_use_grad_checkpointing", False),
            )[0]

            xs = (1 - t_mid) * noise + t_mid * x  # (b, m, d)
            with torch.no_grad():
                u_mid = self.velocity_estimator(
                    tokens=xs,  # (b, m, d)
                    t_start=t_mid,  # (b,)
                    t_end=t_end,  # (b,)
                    cfg_scale=cfg_scale,  # (b,) not the clipped one
                    cfg_start_time=cfg_start_time,  # (b,)
                    cfg_end_time=cfg_end_time,  # (b,)
                    cond=cond_tokens,  # (b, n, d)  not dropped
                    cond_drop_mask=None,  # (b,)
                    modality_idxs=[0],  # avg velocity and velocity
                    attn_backend=None,  # "jvp_flash",
                    # ffn_use_grad_checkpointing=self.optim_config.get("ffn_use_grad_checkpointing", False),
                    rope_coord_tokens=rope_coord_dict.get("rope_coord_tokens"),
                    rope_coord_cond=rope_coord_dict.get("rope_coord_cond"),
                    rope_coord_t_start=rope_coord_dict.get("rope_coord_t_start"),
                    rope_coord_t_end=rope_coord_dict.get("rope_coord_t_end"),
                    rope_coord_t_delta=rope_coord_dict.get("rope_coord_t_delta"),
                    rope_coord_cfg_scale=rope_coord_dict.get("rope_coord_cfg_scale"),
                    rope_coord_cfg_start_time=rope_coord_dict.get("rope_coord_cfg_start_time"),
                    rope_coord_cfg_end_time=rope_coord_dict.get("rope_coord_cfg_end_time"),
                    rope_use_grad_checkpointing=self.optim_config.get("rope_use_grad_checkpointing", False),
                )[0]
                u_target = alpha * v + (1 - alpha) * u_mid

        else:
            alpha_mode = "meanflow"
            # meanflow
            with torch.no_grad():
                v_c_compound_target = self.velocity_estimator(
                    tokens=xr,  # (b, m, d)
                    t_start=t_start,  # (b,)
                    t_end=t_start,  # (b,)
                    cfg_scale=cfg_scale,  # (b,) clipped
                    cfg_start_time=torch.zeros_like(cfg_scale)
                    if cfg_scale is not None
                    else None,  # (b,) we want the exact cfg_scale
                    cfg_end_time=torch.ones_like(cfg_scale)
                    if cfg_scale is not None
                    else None,  # (b,) we want the exact cfg_scale
                    cond=cond_tokens,  # (b, n, d)
                    cond_drop_mask=None,
                    modality_idxs=[0],  # velocity head only
                    attn_backend=None,  # faster
                    rope_coord_tokens=rope_coord_dict.get("rope_coord_tokens"),
                    rope_coord_cond=rope_coord_dict.get("rope_coord_cond"),
                    rope_coord_t_start=rope_coord_dict.get("rope_coord_t_start"),
                    rope_coord_t_end=rope_coord_dict.get("rope_coord_t_end"),
                    rope_coord_t_delta=rope_coord_dict.get("rope_coord_t_delta"),
                    rope_coord_cfg_scale=rope_coord_dict.get("rope_coord_cfg_scale"),
                    rope_coord_cfg_start_time=rope_coord_dict.get("rope_coord_cfg_start_time"),
                    rope_coord_cfg_end_time=rope_coord_dict.get("rope_coord_cfg_end_time"),
                    rope_use_grad_checkpointing=self.optim_config.get("rope_use_grad_checkpointing", False),
                )[0]

            def u_fn(
                x: torch.Tensor,  # (b, n, d)
                r: torch.Tensor,  # (b,)
                t: torch.Tensor,  # (b,)
            ):
                u_est = self.velocity_estimator(
                    tokens=x,  # (b, m, d)
                    t_start=r,  # (b,)
                    t_end=t,  # (b,)
                    cfg_scale=cfg_scale,  # (b,) not the clipped one
                    cfg_start_time=cfg_start_time,  # (b,)
                    cfg_end_time=cfg_end_time,  # (b,)
                    cond=cond_tokens,  # (b, n, d)  not dropped
                    cond_drop_mask=None,  # (b,)
                    modality_idxs=None,  # avg velocity and velocity
                    attn_backend=self.optim_config.get("jvp_attn_backend", "math"),  # see `jvp_attn_backend`
                    # ffn_use_grad_checkpointing=self.optim_config.get("ffn_use_grad_checkpointing", False),
                    rope_coord_tokens=rope_coord_dict.get("rope_coord_tokens"),
                    rope_coord_cond=rope_coord_dict.get("rope_coord_cond"),
                    rope_coord_t_start=rope_coord_dict.get("rope_coord_t_start"),
                    rope_coord_t_end=rope_coord_dict.get("rope_coord_t_end"),
                    rope_coord_t_delta=rope_coord_dict.get("rope_coord_t_delta"),
                    rope_coord_cfg_scale=rope_coord_dict.get("rope_coord_cfg_scale"),
                    rope_coord_cfg_start_time=rope_coord_dict.get("rope_coord_cfg_start_time"),
                    rope_coord_cfg_end_time=rope_coord_dict.get("rope_coord_cfg_end_time"),
                    rope_use_grad_checkpointing=self.optim_config.get("rope_use_grad_checkpointing", False),
                )[0]  # (b, m, d), (b, m, d)
                return u_est

            # Different from original MeanFlow, we use predicted v in the jvp
            u, du_dt = torch.func.jvp(
                func=u_fn,
                primals=(xr, t_start, t_end),
                tangents=(v_c_compound_target.detach(), torch.ones_like(t_start), torch.zeros_like(t_end)),
                has_aux=False,
            )  # (b, m, d), (b, m, d)

            # compound velocity V = u - (t - r) * stopgrad(dudt)
            dt_dudt = (t_end - t_start).reshape(b, 1, 1) * du_dt.detach()

            # clamp dt_dudt
            imf_max_abs_dt_dudt = self.optim_config.get("imf_max_abs_dt_dudt", None)
            if imf_max_abs_dt_dudt is not None:
                dt_dudt = dt_dudt.clamp(min=-abs(float(imf_max_abs_dt_dudt)), max=abs(float(imf_max_abs_dt_dudt)))

            u_target = v + dt_dudt

        # adaptive loss.  Ref: Consistency models made easy https://arxiv.org/pdf/2406.14548
        def adp_wt_fn(ll):
            # loss = loss / (loss + eps)
            adp_wt = (ll + 1e-6).abs()  # (*,)
            return ll / adp_wt.detach()  # (*,)

        # improved MeanFlow objective is conceptually v-loss
        loss_u_raw = (
            torch.nn.functional.mse_loss(
                input=u,  # main difference between supervision of u and v
                target=u_target.detach(),
                reduction="none",
            )
            .reshape(b, -1)
            .mean(dim=-1)
        )  # (b,)
        if self.optim_config["use_apt_fn"]:
            loss_u = adp_wt_fn(loss_u_raw)  # (b,)
        else:
            loss_u = loss_u_raw  # (b,)

        loss = loss_u.mean()

        num_fm = inst_mask.sum()
        num_mf = b - num_fm

        return dict(
            loss=loss,  # (,)
            loss_u_raw=loss_u_raw.item(),
            loss_u_fm_raw=(loss_u_raw[inst_mask].sum() / num_fm.clamp(min=1)).item(),  # (,)
            loss_u_mf_raw=(loss_u_raw[~inst_mask].sum() / num_mf.clamp(min=1)).item(),  # (,)
            alpha=alpha,  # (,)
            alpha_mode=alpha_mode,  # str
            dudt_avg=du_dt.detach().mean().item() if du_dt is not None else None,  # (,)
            dudt_std=du_dt.detach().std().item() if du_dt is not None else None,
            dudt_max=du_dt.detach().max().item() if du_dt is not None else None,
            dudt_min=du_dt.detach().min().item() if du_dt is not None else None,
            dt_dudt_avg=dt_dudt.detach().mean().item() if dt_dudt is not None else None,  # (,)
            dt_dudt_std=dt_dudt.detach().std().item() if dt_dudt is not None else None,
            dt_dudt_max=dt_dudt.detach().max().item() if dt_dudt is not None else None,
            dt_dudt_min=dt_dudt.detach().min().item() if dt_dudt is not None else None,
        )

    def fd_compute_loss(
        self,
        x: torch.Tensor,
        cond_tokens: torch.Tensor,
        rgb: torch.Tensor,  # (b, q, h, w, 3rgb) [0, 1] straight
        alpha: torch.Tensor,  # (b, q, h, w, 1)  [0, 1]
        H_c2w: torch.Tensor,  # (b, q, 4, 4)
        intrinsic: torch.Tensor,  # (b, q, 3, 3)
        xyz_w: torch.Tensor,  # (b, n, 3xyz_w)
        num_steps: int = 1,
        grad_method: str = "unrolled",
    ) -> T.Dict[str, torch.Tensor]:
        """
        Args:
            x:
                (b, nl, dl)
            cond_tokens:
                (b, m, d)
            num_steps:
                Number of mean-flow Euler steps in the differentiable rollout.
            grad_method:
                ``"unrolled"`` | ``"per_step_grad_ckpt"``, forwarded to
                ``imf_sampling_with_grad``. Only matters once ``num_steps`` > 1.

        Returns:
            loss:
                (,), total loss to be optimized
            {loss_name}:
                (,), individual loss to be logged
        """
        b, q, h, w, _3rgb = rgb.shape

        if isinstance(self.velocity_estimator, dit_imf.MultiHeadFullSelfDiffusionTransformer):
            # sample shape latent
            sampled_latent = self.imf_sampling_with_grad(
                x0=torch.randn(b, self.num_latent, self.dim_latent, device=self.device),  # (b, num_latent, dim_latent)
                use_ema=False,
                cfg_scale=1,  # no model trained with cfg_scale yet
                cfg_start_time=0,
                cfg_end_time=1,
                num_steps=num_steps,
                cond_tokens=cond_tokens,  # (b, num_cond_tokens, dim_cond_token)
                method="euler",
                grad_method=grad_method,
            )  # (b, num_latent, dim_latent)
        else:
            raise NotImplementedError("not implemented yet")

        # map back to the original scale
        # sampled_x = self.unnormalize_latents(sampled_x)  # (b, nl, dl)

        sampled_dict = self.unnormalize_latents_v2(normalized_latents=sampled_latent)
        sampled_x = sampled_dict["feature"]  # (b, nl, dl)
        latent_coord = sampled_dict.get("xyz", None)  # (b, nl, 3)

        return self._render_and_compute_image_loss(
            sampled_x=sampled_x,  # (b, nl, dl) unnormalized feature
            latent_coord=latent_coord,  # (b, nl, 3) or None
            rgb=rgb,  # (b, q, h, w, 3rgb) [0, 1] straight
            alpha=alpha,  # (b, q, h, w, 1) [0, 1]
            H_c2w=H_c2w,  # (b, q, 4, 4)
            intrinsic=intrinsic,  # (b, q, 3, 3)
            xyz_w=xyz_w,  # (b, n, 3xyz_w) or None
        )

    def _render_and_compute_image_loss(
        self,
        sampled_x: torch.Tensor,  # (b, nl, dl) unnormalized feature
        latent_coord: torch.Tensor,  # (b, nl, 3) or None
        rgb: torch.Tensor,  # (b, q, h, w, 3rgb) [0, 1] straight
        alpha: torch.Tensor,  # (b, q, h, w, 1)  [0, 1]
        H_c2w: torch.Tensor,  # (b, q, 4, 4)
        intrinsic: torch.Tensor,  # (b, q, 3, 3)
        xyz_w: torch.Tensor,  # (b, n, 3xyz_w) or None
    ) -> T.Dict[str, torch.Tensor]:
        """Render a (differentiable) sampled latent and compute image-space losses.

        Shared by ``fd_compute_loss`` (single-step imf rollout) and
        ``e2e_compute_loss`` (multi-step ODE rollout). Renders ``sampled_x`` from
        the given views, then computes conditioning-view reconstruction (L1 / SSIM
        / LPIPS) + FD + MIND losses. Gradients flow through the (frozen) renderer
        back into ``sampled_x``.

        Args:
            sampled_x:
                (b, nl, dl), unnormalized latent feature (already unnormalized).
            latent_coord:
                (b, nl, 3) or None, per-token xyz when include_latent_coord.
            rgb:
                (b, q, h, w, 3rgb) [0, 1] straight, ground-truth views.
            alpha:
                (b, q, h, w, 1) [0, 1], ground-truth alpha.
            H_c2w:
                (b, q, 4, 4), camera-to-world for each view.
            intrinsic:
                (b, q, 3, 3), intrinsics for each view.
            xyz_w:
                (b, n, 3xyz_w) or None, occupancy points when init from given xyz.

        Returns:
            loss:
                (,), total image-space loss to be optimized.
            {loss_name}:
                (,), individual losses to be logged, plus gen/ref image tensors.
        """
        b, q, h, w, _3rgb = rgb.shape

        # render images from the same views as the gt
        if self.optim_config.get("fd_render_method", "gaussian") == "gaussian":
            gs_dicts = self.pretrained_tokenizer.inference_estimate_gaussians(
                fpoint_latent=sampled_x.float(),  # (b, nl, dl)
                init_coord_src=self.optim_config["fd_init_coord_src"],  # "voxel_decoder"
                init_coord=None,
                latent_coord=latent_coord,
                given_occ_xyz_w=xyz_w,  # (b, n, 3) or None
                num_points_for_sample_xyz=self.optim_config["fd_num_sample_points_for_occ"],
                method_for_sample_xyz=self.optim_config["fd_sampling_method"],
                steps_for_sample_xyz=self.optim_config["fd_sampling_steps"],
                occ_grid_no_grad=self.optim_config["fd_occ_grid_no_grad"],
            )  # list of (b,)

            render_dict = self.pretrained_tokenizer.render_gaussians(
                gs_dicts=gs_dicts,
                H_c2w=H_c2w,  # (b, q, 4, 4)
                intrinsic=intrinsic,  # (b, q, 3, 3)
                width_px=w,
                height_px=h,
            )
            est_premultiplied_rgb = render_dict["premultiplied_rgb"]  # (b, q, h, w, 3rgb) [0, 1] black bg
            est_alpha = render_dict["alpha"]  # (b, q, h, w, 1) [0, 1]

        elif self.optim_config.get("fd_render_method", "gaussian") == "image":
            # print(f"({self.global_rank}) rendering with image decoder", flush=True)

            assert self.pretrained_tokenizer.image_decoder is not None
            render_dict = self.pretrained_tokenizer.estimate_image(
                fpoint_latent=sampled_x,  # (b, nl, dl)
                H_c2w=H_c2w,  # (b, q, 4, 4)
                intrinsic=intrinsic,  # (b, q, 3, 3)
                width_px=w,
                height_px=h,
                return_image=True,
                latent_coord=None,
            )
            est_premultiplied_rgb = render_dict["rgb_map"]  # (b, q, h, w, 3rgb) [0, 1] black bg
            est_alpha = render_dict["alpha_map"][..., 0:1]  # (b, q, h, w, 1) [0, 1]
        else:
            raise NotImplementedError(f"{self.optim_config.get('fd_render_method')} not implemented yet")

        # reconstruction loss on the input view
        # this is important as both fd loss and mind loss are distributional constraints -- they do not
        # care if the conditioning view looks like the input image.
        if self.optim_config.get("loss_weight_fd_cond_view_rgb", 0) > 1e-8:
            loss_cond_view_rgb_dict = self.pretrained_tokenizer.compute_loss_recon(
                est=est_premultiplied_rgb[:, : self.num_cond_views],  # (b, q', h, w, d)   [0, 1] black bg
                tgt=(
                    rgb[:, : self.num_cond_views] * alpha[:, : self.num_cond_views]
                ),  # (b, q' h, w, 3rgb) [0, 1] black bg
                loss_weight_l1=self.optim_config.get("loss_weight_fd_cond_view_rgb_l1", 1),
                loss_weight_ssim=self.optim_config.get("loss_weight_fd_cond_view_rgb_ssim", 0),
                loss_weight_lpips=self.optim_config.get("loss_weight_fd_cond_view_rgb_lpips", 0.2),
                compute_psnr=True,
            )
            loss_cond_view_rgb = loss_cond_view_rgb_dict["loss"]  # (,)
            del loss_cond_view_rgb_dict["loss"]
        else:
            loss_cond_view_rgb_dict = dict()
            loss_cond_view_rgb = None

        if self.optim_config.get("loss_weight_fd_cond_view_alpha", 0) > 1e-8:
            loss_cond_view_alpha_dict = self.pretrained_tokenizer.compute_loss_recon(
                est=est_alpha[:, : self.num_cond_views].expand(-1, -1, -1, -1, 3),  # (b, q', h, w, d)   [0, 1] black bg
                tgt=alpha[:, : self.num_cond_views].expand(-1, -1, -1, -1, 3),  # (b, q', h, w, 3rgb) [0, 1] black bg
                loss_weight_l1=self.optim_config.get("loss_weight_fd_cond_view_alpha_l1", 1),
                loss_weight_ssim=self.optim_config.get("loss_weight_fd_cond_view_alpha_ssim", 0),
                loss_weight_lpips=self.optim_config.get("loss_weight_fd_cond_view_alpha_lpips", 0.2),
                compute_psnr=True,
            )
            loss_cond_view_alpha = loss_cond_view_alpha_dict["loss"]  # (,)
            del loss_cond_view_alpha_dict["loss"]
        else:
            loss_cond_view_alpha_dict = dict()
            loss_cond_view_alpha = None

        # compute fd / mind losses. Hoist gen / ref tensors out of the loops
        # since both FD and MIND consume the same (bq, 3, h, w) inputs.
        gen_rgb = est_premultiplied_rgb.flatten(start_dim=0, end_dim=1).permute(0, 3, 1, 2)  # (bq, 3rgb, h, w) [0, 1]
        ref_rgb = (rgb * alpha).flatten(start_dim=0, end_dim=1).permute(0, 3, 1, 2)  # (bq, 3rgb, h, w) [0, 1]
        gen_alpha = (
            est_alpha.flatten(start_dim=0, end_dim=1).permute(0, 3, 1, 2).expand(-1, 3, -1, -1)
        )  # (bq, 3rgb, h, w) [0, 1]
        ref_alpha = (
            alpha.flatten(start_dim=0, end_dim=1).permute(0, 3, 1, 2).expand(-1, 3, -1, -1)
        )  # (bq, 3rgb, h, w) [0, 1]

        # FD on RGB
        loss_fd_rgb = gen_rgb.new_zeros(())  # tensor zero so empty list still yields a backward-able loss
        all_loss_rgb_dict = dict()  # name -> loss
        for fd_loss_fn in self.fd_loss_rgb_fns:
            ldict = fd_loss_fn(gen_images=gen_rgb, ref_images=ref_rgb)
            loss_fd_rgb = loss_fd_rgb + ldict["loss"]
            for loss_name, loss_val in ldict.items():
                if loss_name == "loss":
                    continue
                all_loss_rgb_dict[f"fd_{loss_name}_rgb"] = loss_val

        # FD on alpha
        loss_fd_alpha = gen_alpha.new_zeros(())
        all_loss_alpha_dict = dict()  # name -> loss
        for fd_loss_fn in self.fd_loss_alpha_fns:
            ldict = fd_loss_fn(gen_images=gen_alpha, ref_images=ref_alpha)
            loss_fd_alpha = loss_fd_alpha + ldict["loss"]
            for loss_name, loss_val in ldict.items():
                if loss_name == "loss":
                    continue
                all_loss_alpha_dict[f"fd_{loss_name}_alpha"] = loss_val

        # MIND on RGB
        loss_mind_rgb = gen_rgb.new_zeros(())
        for mind_loss_fn in self.mind_loss_rgb_fns:
            ldict = mind_loss_fn(gen_images=gen_rgb, ref_images=ref_rgb)
            loss_mind_rgb = loss_mind_rgb + ldict["loss"]
            for loss_name, loss_val in ldict.items():
                if loss_name == "loss":
                    continue
                all_loss_rgb_dict[f"mind_{loss_name}_rgb"] = loss_val

        # MIND on alpha
        loss_mind_alpha = gen_alpha.new_zeros(())
        for mind_loss_fn in self.mind_loss_alpha_fns:
            ldict = mind_loss_fn(gen_images=gen_alpha, ref_images=ref_alpha)
            loss_mind_alpha = loss_mind_alpha + ldict["loss"]
            for loss_name, loss_val in ldict.items():
                if loss_name == "loss":
                    continue
                all_loss_alpha_dict[f"mind_{loss_name}_alpha"] = loss_val

        loss = (
            self.optim_config["loss_weight_fd_rgb"] * loss_fd_rgb
            + self.optim_config["loss_weight_fd_alpha"] * loss_fd_alpha
            + self.optim_config.get("loss_weight_mind_rgb", 0) * loss_mind_rgb
            + self.optim_config.get("loss_weight_mind_alpha", 0) * loss_mind_alpha
        )
        if loss_cond_view_rgb is not None:
            loss = loss + self.optim_config.get("loss_weight_fd_cond_view_rgb", 0) * loss_cond_view_rgb
        if loss_cond_view_alpha is not None:
            loss = loss + self.optim_config.get("loss_weight_fd_cond_view_alpha", 0) * loss_cond_view_alpha

        out_dict = dict(
            loss=loss,  # (,)
            **all_loss_rgb_dict,
            **all_loss_alpha_dict,
            #
            gen_rgb=gen_rgb.reshape(b, q, 3, h, w).permute(0, 1, 3, 4, 2),  # (b, q, h, w, 3rgb) [0, 1] premultiplied
            ref_rgb=ref_rgb.reshape(b, q, 3, h, w).permute(0, 1, 3, 4, 2),  # (b, q, h, w, 3rgb) [0, 1] premultiplied
            gen_alpha=gen_alpha.reshape(b, q, 3, h, w).permute(
                0, 1, 3, 4, 2
            ),  # (b, q, h, w, 3rgb) [0, 1] premultiplied
            ref_alpha=ref_alpha.reshape(b, q, 3, h, w).permute(
                0, 1, 3, 4, 2
            ),  # (b, q, h, w, 3rgb) [0, 1] premultiplied
        )

        if loss_cond_view_rgb_dict is not None:
            for key, val in loss_cond_view_rgb_dict.items():
                out_dict[f"cond_rgb_{key}"] = val
        if loss_cond_view_alpha_dict is not None:
            for key, val in loss_cond_view_alpha_dict.items():
                out_dict[f"cond_alpha_{key}"] = val

        return out_dict

    def _e2e_estimate_velocity(
        self,
        t: torch.Tensor,  # (b,)
        x: torch.Tensor,  # (b, nl, dl)
        cond_tokens: torch.Tensor,  # (b, nc, d)
        cfg_scale: float = 1.0,
        ffn_use_grad_checkpointing: T.Union[bool, int] = False,
        use_ema: bool = False,
    ) -> torch.Tensor:
        """Grad-enabled flow-matching velocity for the e2e sampler, with optional CFG.

        When ``cfg_scale != 1`` guidance is applied via ``forward_with_cfg_mode2``
        (the model is doubled internally into conditional + unconditional). Otherwise
        this delegates to ``estimate_velocity`` (a single conditional forward).

        Args:
            t:
                (b,), current time in [0, 1].
            x:
                (b, nl, dl), current (normalized) latent state.
            cond_tokens:
                (b, nc, d), image conditioning tokens.
            cfg_scale:
                classifier-free guidance scale; 1.0 disables guidance.
            ffn_use_grad_checkpointing:
                bool or every-n-layers int; recompute each block's FFN in backward.
            use_ema:
                read ``velocity_estimator_ema`` instead of the live weights. Only
                meaningful for a read-only evaluation (a DMD score, say) -- the EMA
                copy is frozen, so a rollout through it carries no gradient.

        Returns:
            (b, nl, dl), estimated velocity.
        """
        model = self.velocity_estimator_ema.module if use_ema else self.velocity_estimator
        assert isinstance(model, dit.DiffusionTransformer), (
            f"e2e mode currently supports dit.DiffusionTransformer, got {type(model)}"
        )

        b, m, d = x.shape
        t = t.expand(b)  # (b,)

        use_cfg = (cfg_scale is not None) and (float(cfg_scale) != 1.0) and (cond_tokens is not None)

        if not use_cfg:
            # Force deterministic (no) conditioning dropout so the rollout is reproducible in
            # the checkpoint recompute / adjoint reverse-solve. Without this, train-mode
            # ConditionEmbedder would randomly drop the conditioning at each ODE step.
            cond_drop_ids = torch.zeros(b, dtype=torch.bool, device=x.device)  # (b,) all-False
            return self.estimate_velocity(
                t=t,  # (b,)
                x=x,  # (b, m, d)
                cond_tokens=cond_tokens,  # (b, nc, d)
                cond_drop_ids=cond_drop_ids,  # (b,) never drop conditioning during sampling
                cond_use_grad_checkpointing=self.optim_config["dit_cond_use_grad_checkpointing"],
                ffn_use_grad_checkpointing=ffn_use_grad_checkpointing,
                use_ema=use_ema,
            )  # (b, m, d)

        # classifier-free guidance: uncond + cfg_scale * (cond - uncond), doubled inside the model
        rope_coord_dict = self.construct_rope_coords(
            x=x,
            num_cond_tokens=cond_tokens.shape[1] if cond_tokens is not None else 0,
        )
        est_ut = model.forward_with_cfg_mode2(
            tokens=x,  # (b, m, d)
            t=t,  # (b,)
            cond=cond_tokens,  # (b, nc, d)
            cfg_scale=float(cfg_scale),
            cond_use_grad_checkpointing=self.optim_config["dit_cond_use_grad_checkpointing"],
            ffn_use_grad_checkpointing=ffn_use_grad_checkpointing,
            rope_coord_tokens=rope_coord_dict.get("rope_coord_tokens"),
            rope_use_grad_checkpointing=self.optim_config.get("rope_use_grad_checkpointing", False),
            rmsnorm_use_grad_checkpointing=self.optim_config.get("rmsnorm_use_grad_checkpointing", False),
            debug=self.debug,
        )  # (b, m, d)
        return est_ut  # (b, m, d)

    def _e2e_integrator_step(
        self,
        func: T.Callable,  # _ODEFuncModule, called as func(t, x)
        x: torch.Tensor,  # (b, nl, dl)
        t0: torch.Tensor,  # (,)
        t1: torch.Tensor,  # (,)
        method: str,
        grad_weight: float = 1.0,
    ) -> torch.Tensor:
        """
        One euler / heun integrator step of dx/dt = func(t, x) (fp32 accumulation).
        This is called when ode_adjoint is not used (eg, unroll, grad_checkpointing).

        Args:
            func:
                velocity module, called as ``func(t, x) -> (b, nl, dl)`` in fp32.
            x:
                (b, nl, dl), current state.
            t0:
                (,), current time.
            t1:
                (,), next time.
            method:
                ``"euler"`` or ``"heun"``.
            grad_weight:
                PER-STEP GRADIENT WEIGHT ``w_k``; 1.0 leaves this step exactly as it was.
                Applied to the velocity estimator's PARAMETERS and to the conditioning --
                everything this step's velocity function reads except the state -- so the
                step's own contribution to ``dL/dtheta`` is scaled by ``w_k`` while the
                adjoint passed back to the earlier steps is untouched. See
                ``grad_scaled_parameters``.

                Entered HERE rather than by the caller because this function is what
                ``torch.utils.checkpoint`` wraps, so a recompute re-enters it.

        Returns:
            (b, nl, dl), state at t1.
        """
        with torch.autocast(device_type=x.device.type, enabled=False):
            h = (t1 - t0).float()  # (,)
            x = x.float()
            with grad_scaled_parameters(self.velocity_estimator, grad_weight):
                v0 = func(t0, x, grad_weight=grad_weight).float()  # (b, nl, dl)  inside func autocast may be enabled
                if method == "euler":
                    return x + h * v0  # (b, nl, dl)
                elif method == "heun":
                    x_pred = x + h * v0  # (b, nl, dl)
                    # Same weight for both evaluations: both belong to step k, so scaling each
                    # by w_k scales the step's TOTAL contribution by w_k.
                    v1 = func(
                        t1,
                        x_pred,
                        grad_weight=grad_weight,
                    ).float()  # (b, nl, dl)  inside func autocast may be enabled
                    return x + 0.5 * h * (v0 + v1)  # (b, nl, dl)
                else:
                    raise NotImplementedError(f"unknown e2e integrator method: {method!r}")

    def e2e_sample_latent_with_grad(
        self,
        x0: torch.Tensor,  # (b, nl, dl) initial noise
        cond_tokens: torch.Tensor,  # (b, nc, d)
        num_steps: int,
        method: str = "euler",
        grad_method: str = "per_step_grad_ckpt",
        cfg_scale: float = 1.0,
        ffn_use_grad_checkpointing: T.Union[bool, int] = False,
        adjoint_rtol: float = 1e-3,
        adjoint_atol: float = 1e-4,
        grad_probe: T.Optional[T.Dict[int, T.Dict[str, T.Any]]] = None,
        backprop_from_t: T.Optional[float] = None,
        grad_weight_func: T.Optional[str] = None,
        grad_weight_at_t: T.Optional[T.Sequence[T.Sequence[float]]] = None,
    ) -> torch.Tensor:
        """Integrate the flow ODE from ``t_eps`` to 1 with gradients, returning x(1).

        Three interchangeable backprop strategies share one velocity module so they
        integrate identical dynamics:

        - ``unrolled``: plain autograd through every step. O(num_steps) activation
          memory (pair with ``ffn_use_grad_checkpointing`` to bound it).
        - ``per_step_grad_ckpt``: wrap each integrator step in
          ``torch.utils.checkpoint`` -> ~one forward's activations regardless of
          num_steps, with exact discrete gradients. Recommended.
        - ``ode_adjoint``: torchdiffeq continuous adjoint. O(1) activations; passes
          ``adjoint_params`` (velocity params + cond_tokens) so the image encoder
          receives gradients.

        The rollout runs with stochastic depth off (deterministic dynamics) and with
        autocast disabled at the ODE boundary; the velocity module re-enables autocast
        internally for the network forward, so accumulation stays fp32.

        Args:
            x0:
                (b, nl, dl), initial noise (standard Gaussian in normalized space).
            cond_tokens:
                (b, nc, d), image conditioning tokens (require grad).
            num_steps:
                number of INTEGRATOR STEPS, the same convention as every other sampler
                here -- so one `num_steps` integrates the same trajectory whether or not
                gradients are wanted. Must be >= 1.
            method:
                integrator; "euler" or "heun" for the unrolled / per-step paths; a
                torchdiffeq solver name (e.g. "euler") for ode_adjoint.
            grad_method:
                "unrolled" | "per_step_grad_ckpt" | "ode_adjoint".
            cfg_scale:
                classifier-free guidance scale; 1.0 disables guidance.
            ffn_use_grad_checkpointing:
                forwarded to each network forward.
            adjoint_rtol / adjoint_atol:
                tolerances for ode_adjoint adaptive solvers (ignored for fixed euler).
            grad_probe:
                DIAGNOSTIC, opt-in. When given, a backward hook on every integrator state
                fills it with ``{k: {"t": t_k, "norm": ||dL/dx_k||}}`` for
                ``k = 1..num_steps`` -- the direct read on whether an unrolled objective is
                vanishing (the norm decaying as ``k`` falls, so the early high-noise steps
                receive nothing) or exploding in the tail. ``t`` is recorded from THIS
                integrator's grid so a plot never re-derives it. The dict is populated
                during ``backward()``, so the caller must read it AFTER that returns, and it
                stays EMPTY under ``no_grad``.

                Note ``x_0`` is excluded: it is the sampled noise and does not require
                grad, so the profile spans ``t_eps + h .. 1`` rather than starting at 0.

                Costs nothing: these states are already retained (under
                ``per_step_grad_ckpt`` they ARE the checkpoint boundaries), so this adds one
                ``norm()`` per step and no memory. Not supported on the ``ode_adjoint``
                path, which does not materialize per-step states at all -- requesting it
                there raises rather than silently returning an empty dict.
            backprop_from_t:
                TRUNCATED BACKPROP (DRaFT-K), parameterized by TIME. Steps whose output time
                is below this threshold run under ``no_grad`` and are detached, so only the
                tail of the trajectory carries gradient. None (default) = full backprop.

                Why time and not a step count, and why truncate at all: see
                ``resolve_backprop_start_step``. Short version -- backprop through a long
                unroll of a TIED-WEIGHT network amplifies as it propagates back (measured
                ~2x per Euler step in the middle of the trajectory on this recipe, ~400x
                overall), so the full gradient is dominated by the most sensitive
                mid-trajectory directions and ``grad_clip`` ends up being the real step-size
                control. Truncating to the flat tail makes the objective well-conditioned by
                construction instead.

                NOT free: it discards most of the gradient MAGNITUDE, so it changes the
                objective and needs an A/B plus a re-tuned lr / grad_clip. Also incompatible
                with ``ode_adjoint`` for the same reason as ``grad_probe``.

                The forward pass is untouched -- ``no_grad`` does not change numerics -- so
                the sampled ``x1`` is identical to a full rollout's; only the graph differs.
            grad_weight_func / grad_weight_at_t:
                PER-STEP GRADIENT WEIGHTS ``w(t)``, the continuous form of
                ``backprop_from_t``. Treating each integrator step as its own network, ``w_k``
                is that step's learning-rate multiplier: the parameter gradient becomes
                ``sum_k w_k g_k`` instead of ``sum_k g_k``. None (default) = all ones, which
                is byte-for-byte the previous behavior.

                Composes with ``backprop_from_t`` rather than excluding it: that knob buys
                memory and compute (truncated steps retain no activations and are never
                recomputed), while this buys conditioning. A leading run of zero weights is
                routed to the same detach path automatically. See
                ``resolve_step_grad_weights`` for both, and ``grad_scaled_parameters`` for
                how a weight is applied.

                Like truncation, this changes the gradient MAGNITUDE (the weights are used
                raw, never renormalized), so it wants ``lr`` / ``grad_clip`` retuned. The
                forward pass is exactly unchanged: ``grad_scale`` is a forward identity.

        Raises:
            NotImplementedError: On an unknown ``grad_method``, or ``grad_probe`` with
                ``ode_adjoint``.

        Returns:
            (b, nl, dl), the sampled latent at t=1 (still normalized).
        """
        b, nl, dl = x0.shape
        device = x0.device

        # capture autocast state at call time (Lightning has autocast active in _step)
        device_type = device.type
        autocast_enabled = torch.is_autocast_enabled()
        autocast_dtype = torch.get_autocast_gpu_dtype() if autocast_enabled else torch.bfloat16

        func = _ODEFuncModule(
            velocity_fn=self._e2e_estimate_velocity,
            cond_tokens=cond_tokens,  # (b, nc, d)
            cfg_scale=cfg_scale,
            autocast_enabled=autocast_enabled,
            autocast_dtype=autocast_dtype,
            ffn_use_grad_checkpointing=ffn_use_grad_checkpointing,
        )

        # num_steps + 1 POINTS, hence num_steps intervals -- matching
        # `flow_matching_sampling`, `imf_sampling_with_grad`,
        # `imf_instantaneous_sampling` and `ode_solvers.odeint` (whose `ts` docstring
        # reads "(num_steps+1,)"). All of them now agree that `num_steps` counts steps.
        assert num_steps >= 1, f"num_steps must be >= 1, got {num_steps}"
        ts = torch.linspace(self.t_eps, 1.0, num_steps + 1, device=device, dtype=torch.float32)  # (num_steps + 1,)
        x0 = x0.float()  # (b, nl, dl) fp32 accumulation

        # Disable autocast at the ODE boundary; the velocity module re-enables it internally
        # for the network forward, so the ODE accumulation stays fp32.
        #
        # We deliberately do NOT toggle eval() here: checkpoint recompute (per_step_grad_ckpt)
        # and the adjoint reverse-solve run during backward, after this function returns, when
        # the module is back in train mode -- a train/eval mismatch there would corrupt
        # gradients. Determinism of the dynamics is instead guaranteed at the source:
        # drop_path=0 in the e2e config and cond_drop_ids=0 forced in _e2e_estimate_velocity,
        # so no train-mode stochasticity enters the rollout regardless of the module's mode.
        with torch.autocast(device_type=device_type, enabled=False):
            if grad_method == "ode_adjoint":
                assert backprop_from_t is None, (
                    "backprop_from_t is not supported with grad_method='ode_adjoint': the continuous "
                    "adjoint re-solves the whole trajectory in backward rather than stepping through "
                    "retained states, so there is no per-step boundary to truncate at. Use 'unrolled' "
                    "or 'per_step_grad_ckpt'."
                )
                assert grad_probe is None, (
                    "grad_probe is not supported with grad_method='ode_adjoint': the continuous "
                    "adjoint never materializes per-step states, so there is nothing to hook. Use "
                    "'unrolled' or 'per_step_grad_ckpt' to measure the per-step gradient profile."
                )
                assert grad_weight_func is None, (
                    "grad_weight_func is not supported with grad_method='ode_adjoint': per-step "
                    "weights need per-step velocity evaluations to attach to, and the continuous "
                    "adjoint re-solves the trajectory instead. Use 'unrolled' or "
                    "'per_step_grad_ckpt'."
                )
                from torchdiffeq import odeint_adjoint  # lazy import (optional dependency path)

                # odeint_adjoint drops gradients to closure tensors unless listed here;
                # cond_tokens is included so the image encoder (trainable linear) is trained.
                adjoint_params = tuple(p for p in self.velocity_estimator.parameters() if p.requires_grad)
                if cond_tokens is not None and cond_tokens.requires_grad:
                    adjoint_params = adjoint_params + (cond_tokens,)

                xs = odeint_adjoint(
                    func,
                    x0,  # (b, nl, dl)
                    ts,  # (num_steps+1,)
                    rtol=adjoint_rtol,
                    atol=adjoint_atol,
                    method=method,
                    adjoint_params=adjoint_params,
                )  # (num_steps+1, b, nl, dl)
                x1 = xs[-1]  # (b, nl, dl)

            elif grad_method in ("unrolled", "per_step_grad_ckpt"):
                use_ckpt = grad_method == "per_step_grad_ckpt"
                # Resolved ONCE, outside the loop: the boundary and the weights are properties
                # of the grid, and recomputing them per step would invite them to disagree with
                # what is logged.
                resolved = resolve_step_grad_weights(
                    num_steps=num_steps,
                    t_eps=self.t_eps,
                    grad_weight_func=grad_weight_func,
                    grad_weight_at_t=grad_weight_at_t,
                    backprop_from_t=backprop_from_t,
                )
                step_weights = resolved["weights"]  # (num_steps,) floats
                backprop_start = resolved["backprop_start"]
                x = x0  # (b, nl, dl)
                for i in range(len(ts) - 1):
                    t0 = ts[i]  # (,)
                    t1 = ts[i + 1]  # (,)
                    if i < backprop_start:
                        # Truncated: no graph, so no activations retained and no recompute in
                        # backward -- a compute AND memory saving on top of the conditioning
                        # fix. Values are unchanged; only the gradient path differs.
                        with torch.no_grad():
                            x = self._e2e_integrator_step(func, x, t0, t1, method)  # (b, nl, dl)
                        x = x.detach()
                        continue
                    if use_ckpt:
                        x = torch.utils.checkpoint.checkpoint(
                            self._e2e_integrator_step,
                            func,
                            x,
                            t0,
                            t1,
                            method,
                            step_weights[i],
                            use_reentrant=False,
                        )  # (b, nl, dl)
                    else:
                        x = self._e2e_integrator_step(func, x, t0, t1, method, step_weights[i])  # (b, nl, dl)
                    if grad_probe is not None and x.requires_grad:
                        # 1-based, so x_N (the returned sample, at t = 1) lands at num_steps.
                        # Keyed rather than appended: hooks fire in reverse topological order.
                        # `t` is recorded HERE, from the integrator's own grid, so a consumer
                        # never re-derives it. `t1` because x is the state AFTER this step.
                        # `w` travels with it so a plot can show the EFFECTIVE gradient
                        # (w * ||dL/dx_t||) next to the raw one -- under parameter-space
                        # weighting the hook still measures the true, unweighted adjoint, and
                        # the two curves answer different questions.
                        grad_probe[i + 1] = dict(t=float(t1), w=float(step_weights[i]))
                        x.register_hook(_make_step_grad_probe_hook(probe=grad_probe, step_index=i + 1))
                x1 = x  # (b, nl, dl)

            else:
                raise NotImplementedError(f"unknown e2e_grad_method: {grad_method!r}")

        return x1  # (b, nl, dl)

    def e2e_compute_loss(
        self,
        cond_tokens: torch.Tensor,  # (b, nc, d)
        rgb: torch.Tensor,  # (b, q, h, w, 3rgb) [0, 1] straight
        alpha: torch.Tensor,  # (b, q, h, w, 1) [0, 1]
        H_c2w: torch.Tensor,  # (b, q, 4, 4)
        intrinsic: torch.Tensor,  # (b, q, 3, 3)
        xyz_w: torch.Tensor,  # (b, n, 3xyz_w) or None
        num_steps: int,
        cfg_scale: float,
        grad_method: str,
        ode_method: str = "euler",
        ffn_use_grad_checkpointing: T.Union[bool, int] = False,
    ) -> T.Dict[str, torch.Tensor]:
        """Sample a latent through the flow ODE (with grad), render, image-space losses.

        Unlike ``fd_compute_loss`` (single-step imf rollout on the multi-head model),
        this integrates the standard-FM ``DiffusionTransformer`` for ``num_steps`` via
        ``e2e_sample_latent_with_grad`` and reuses ``_render_and_compute_image_loss``
        (render + FD + MIND + conditioning-view reconstruction). No latent-space loss.

        Args:
            cond_tokens:
                (b, nc, d), image conditioning tokens.
            rgb / alpha / H_c2w / intrinsic:
                ground-truth views to render against (see _render_and_compute_image_loss).
            xyz_w:
                (b, n, 3xyz_w) or None, occupancy points when init from given xyz.
            num_steps:
                number of ODE steps.
            cfg_scale:
                classifier-free guidance scale; 1.0 disables guidance.
            grad_method:
                "unrolled" | "per_step_grad_ckpt" | "ode_adjoint".
            ode_method:
                integrator; "euler" | "heun" (torchdiffeq name for ode_adjoint).
            ffn_use_grad_checkpointing:
                forwarded to each network forward.

        Returns:
            same dict as ``_render_and_compute_image_loss`` (loss + components + images).
        """
        assert isinstance(self.velocity_estimator, dit.DiffusionTransformer)
        b, q, h, w, _3rgb = rgb.shape

        x0 = torch.randn(b, self.num_latent, self.dim_latent, device=self.device)  # (b, nl, dl)
        sampled_latent = self.e2e_sample_latent_with_grad(
            x0=x0,  # (b, nl, dl)
            cond_tokens=cond_tokens,  # (b, nc, d)
            num_steps=num_steps,
            method=ode_method,
            grad_method=grad_method,
            cfg_scale=cfg_scale,
            ffn_use_grad_checkpointing=ffn_use_grad_checkpointing,
            adjoint_rtol=self.optim_config.get("e2e_adjoint_rtol", 1e-3),
            adjoint_atol=self.optim_config.get("e2e_adjoint_atol", 1e-4),
        )  # (b, nl, dl) normalized

        sampled_dict = self.unnormalize_latents_v2(normalized_latents=sampled_latent)
        sampled_x = sampled_dict["feature"]  # (b, nl, dl)
        latent_coord = sampled_dict.get("xyz", None)  # (b, nl, 3) or None

        return self._render_and_compute_image_loss(
            sampled_x=sampled_x,  # (b, nl, dl)
            latent_coord=latent_coord,  # (b, nl, 3) or None
            rgb=rgb,  # (b, q, h, w, 3rgb)
            alpha=alpha,  # (b, q, h, w, 1)
            H_c2w=H_c2w,  # (b, q, 4, 4)
            intrinsic=intrinsic,  # (b, q, 3, 3)
            xyz_w=xyz_w,  # (b, n, 3xyz_w) or None
        )

    def load_img_encoder(self):
        # image encoder
        if self.patch_encoder_name == "dinov2_vitl14_reg_rgb":
            # dim_token: 1024(dino) + 1024(linear)

            # use frozen dino
            self.patch_encoder = SpatialDinov2(
                model_type="dinov2_vitl14_reg",
                dino_layer_idxs=[-1],
                dino_normalize_tokens=False,
                dino_normalize_concat_tokens=True,
                dino_use_cls=True,
                dino_use_registers=True,
                learnable_model_type="linear",
                learnable_model_params=dict(
                    out_channels=1024,
                    input_types=["rgb"],
                    add_layer_norm=False,
                ),
                learnable_model_first_transforms_rgb=True,
                learnable_add_joint_layernorm=False,
                width_px=self.cond_width_px,
                height_px=self.cond_height_px,
                resize_antialias=self.cond_resize_antialias,
                append_patch_center_pinhole=self.cond_use_patch_origin,
                append_patch_center_plucker=self.cond_use_patch_plucker,
            )
        elif self.patch_encoder_name == "dinov2_vitl14_reg_rgba_nonorm":
            # dim_token: 1024(dino) + 1024(linear)

            # use frozen dino
            self.patch_encoder = SpatialDinov2(
                model_type="dinov2_vitl14_reg",
                dino_layer_idxs=[-1],
                dino_normalize_tokens=False,
                dino_normalize_concat_tokens=False,
                dino_use_cls=True,
                dino_use_registers=True,
                learnable_model_type="linear",
                learnable_model_params=dict(
                    out_channels=1024,
                    input_types=["rgb", "alpha"] if not self.cond_use_pixel_plucker else ["rgb", "alpha", "plucker"],
                    add_layer_norm=False,
                ),
                learnable_model_first_transforms_rgb=True,
                learnable_add_joint_layernorm=False,
                width_px=self.cond_width_px,
                height_px=self.cond_height_px,
                resize_antialias=self.cond_resize_antialias,
                append_patch_center_pinhole=self.cond_use_patch_origin,
                append_patch_center_plucker=self.cond_use_patch_plucker,
            )
        elif self.patch_encoder_name == "dinov2_vitl14_reg_rgba":
            # dim_token: 1024(dino) + 1024(linear)

            # use frozen dino
            self.patch_encoder = SpatialDinov2(
                model_type="dinov2_vitl14_reg",
                dino_layer_idxs=[-1],
                dino_normalize_tokens=False,
                dino_normalize_concat_tokens=True,
                dino_use_cls=True,
                dino_use_registers=True,
                learnable_model_type="linear",
                learnable_model_params=dict(
                    out_channels=1024,
                    input_types=["rgb", "alpha"] if not self.cond_use_pixel_plucker else ["rgb", "alpha", "plucker"],
                    add_layer_norm=False,
                ),
                learnable_model_first_transforms_rgb=True,
                learnable_add_joint_layernorm=False,
                width_px=self.cond_width_px,
                height_px=self.cond_height_px,
                resize_antialias=self.cond_resize_antialias,
                append_patch_center_pinhole=self.cond_use_patch_origin,
                append_patch_center_plucker=self.cond_use_patch_plucker,
            )
        elif self.patch_encoder_name == "dinov2_vitl14_reg_rgba_4_11_17_23":
            # dim_token: 5120  # 1024 * 4 dino + 1024 linear

            # use frozen dino
            self.patch_encoder = SpatialDinov2(
                model_type="dinov2_vitl14_reg",
                dino_layer_idxs=[4, 11, 17, 23],
                dino_normalize_tokens=False,
                dino_normalize_concat_tokens=True,
                dino_use_cls=True,
                dino_use_registers=True,
                learnable_model_type="linear",
                learnable_model_params=dict(
                    out_channels=1024,
                    input_types=("rgb", "alpha") if not self.cond_use_pixel_plucker else ["rgb", "alpha", "plucker"],
                    add_layer_norm=False,
                ),
                learnable_model_first_transforms_rgb=True,
                learnable_add_joint_layernorm=False,
                width_px=self.cond_width_px,
                height_px=self.cond_height_px,
                resize_antialias=self.cond_resize_antialias,
                append_patch_center_pinhole=self.cond_use_patch_origin,
                append_patch_center_plucker=self.cond_use_patch_plucker,
            )
        else:
            raise NotImplementedError(self.patch_encoder_name)

    @torch.no_grad()
    @torch.compile
    def inference_sample_latent(
        self,
        cond_rgba: torch.Tensor,  # (b, q, h, w, 4rgba) [0, 1] rgb is straight
        ode_sampling_method: str = "heun",
        ode_num_steps: int = 20,
        cfg_scale: float = 3.0,
        use_ema: bool = True,
        H_c2w: torch.Tensor = None,  # (b, q, 4, 4)
        intrinsic: torch.Tensor = None,  # (b, q, 3, 3)
        drop_camera: torch.Tensor = None,  # (b,) bool
    ):
        """
        Sampling a latent given input conditioning.

        Args:
            cond_rgba:
                (b, q, h, w, 4rgba) [0, 1], rgb is straight.
            ode_sampling_method:
                str, "heun", "euler"
            ode_num_steps:
                int, eg, 20
            cfg_scale:
                float, eg, 3
            use_ema:
                bool, if True, we use the EMA model
            H_c2w:
                (b, q, 4, 4) camera pose. Required when the model consumes cameras
                (cond_use_patch_plucker / cond_use_patch_origin / cond_use_pixel_plucker),
                unless every sample is camera-dropped via `drop_camera`.
            intrinsic:
                (b, q, 3, 3) camera intrinsic at the resolution of cond_rgba.
            drop_camera:
                (b,) bool, True for samples whose camera conditioning should be zeroed. Pass
                all-True to sample a camera-conditioned model in its pose-unknown regime.

        Returns:
            unnormalized_latent:
                (b, nl, dl)  sampled latent, already unnormalized
        """
        assert cond_rgba.ndim == 5
        b, q, h, w, _4rgb = cond_rgba.shape
        assert _4rgb == 4
        cond_rgba = cond_rgba.to(device=self.device)

        # compute conditioning tokens
        cond_tokens = self.get_image_conditioning(
            straight_rgb=cond_rgba[..., :3],  # (b, q, h, w, 3rgb) [0, 1]
            alpha=cond_rgba[..., 3:4],  # (b, q, h, w, 1) [0, 1]
            H_c2w=H_c2w,  # (b, q, 4, 4) or None
            intrinsic=intrinsic,  # (b, q, 3, 3) or None
            drop_camera=drop_camera,  # (b,) bool or None
            use_ema=use_ema,  # keep the cond side on the same snapshot as the DiT
        )  # (b, num_cond_tokens, d)

        # sample shape latent
        sampled_x = self.sampling(
            use_ema=use_ema,
            cfg_scale=cfg_scale,
            num_steps=ode_num_steps,
            x0=torch.randn(b, self.num_latent, self.dim_latent, device=self.device),  # (b, num_latent, dim_latent)
            cond_tokens=cond_tokens,  # (b, num_cond_tokens, dim_cond_token)
            method=ode_sampling_method,
        )  # (b, num_latent, dim_latent)

        # map back to the original scale
        # sampled_x = self.unnormalize_latents(sampled_x)  # (b, nl, dl)

        sampled_dict = self.unnormalize_latents_v2(normalized_latents=sampled_x)

        return dict(
            unnormalized_latent=sampled_dict["feature"],  # (b, nl, d)
            latent_coord=sampled_dict.get("xyz", None),  # (b, nl, 3) or None
        )

    def compute_latent_log_likelihood(
        self,
        normalized_latent: torch.Tensor,  # (b, nl, dl)
        cond_tokens: T.Optional[torch.Tensor] = None,  # (b, num_cond_tokens, dim_cond_token)
        num_steps: int = 50,
        method: str = "heun",
        num_probes: int = 1,
        use_ema: bool = True,
        cfg_scale: float = 1.0,
        generator: T.Optional[torch.Generator] = None,
        printout: bool = False,
    ) -> T.Dict[str, torch.Tensor]:
        """
        Exact-in-the-limit log-likelihood of a latent under THIS model's probability flow.

        Only meaningful for a ``flow_matching`` model: it reads ``estimate_velocity`` as an
        instantaneous velocity field, which is what the continuous change-of-variables needs.
        A mean-flow (imf/tvm/af/fd) checkpoint predicts an AVERAGE velocity over an interval,
        so its ``estimate_velocity`` is not the generator of a probability flow and this would
        return a confident, meaningless number -- hence the ``mode`` check below.

        The model transports ``LinearPath`` noise at t=0 to data at t=1, so with
        ``dx/dt = v(x, t)`` the instantaneous change of variables gives

            log p_1(x_1) = log p_0(x_0) - \\int_0^1 (div v)(x_t, t) dt

        which we evaluate by integrating the ODE BACKWARDS from the given ``x_1`` at t=1 down to
        ``self.t_eps``, accumulating the divergence as we go. ``div v`` is estimated with
        Hutchinson's identity ``div v = E_eps[eps^T (dv/dx) eps]`` over Rademacher probes, the
        vector-Jacobian product coming from ``autograd.grad``: the exact trace would need one
        backward per latent dimension (``nl * dl``, i.e. ~262k here).

        VARIANCE. Each probe is drawn ONCE and held fixed along the whole trajectory (as in
        FFJORD) rather than resampled per step -- resampling is still unbiased but adds variance,
        and a fixed probe is what makes two calls with the same ``generator`` seed comparable.
        That is the intended use: score every method's sample for one object with the SAME probes
        and the same t grid, so the method-to-method DIFFERENCE is a common-random-numbers
        estimate and far tighter than either absolute number. ``log_p1_std`` reports the spread
        over probes so the noise floor is visible rather than assumed.

        PRECISION. Forced to fp32 with autocast disabled. The divergence is a sum of ~262k
        signed terms that very nearly cancel; in bf16 the estimate is dominated by rounding.

        MEASURED, on the 8192x32 flow-matching teacher at 1 sample / H100, heun, 2 probes:
        ~2s per step (one forward + two backwards), so ~60s at 30 steps. The estimate
        DISCRIMINATES strongly -- a sample from the model's own flow scored +0.51 nats/dim
        against -2.09 for white noise -- and the round trip is sound: the reverse ODE recovers
        the x_0 the sample was generated from to 3 decimals in ``x0_sq_norm_per_dim``. But the
        ABSOLUTE value is not converged at these step counts: it drifted 0.526 -> 0.507 ->
        0.492 nats/dim over 15 -> 30 -> 60 steps. That drift is a shared discretization bias,
        so a DIFFERENCE between two samples scored on the same grid is far more trustworthy
        than either number -- one more reason to read this against a reference.

        NO CLASSIFIER-FREE GUIDANCE. A guided field ``v + w(v_cond - v_uncond)`` is a perfectly
        good ODE, but the density it transports is the tilted ``p_cond (p_cond/p_uncond)^(w-1)``
        WITHOUT its normalizing constant, so the resulting number is not a log-likelihood and is
        not comparable across models. The sample being scored may well have been drawn with
        guidance -- that is fine and expected -- but the scoring flow must not be.

        Args:
            normalized_latent:
                (b, nl, dl), the sample to score, in the NORMALIZED space the flow lives in
                (see ``normalize_latent_v2``). Callers holding an unnormalized latent should
                normalize it with THIS model's constants, not the producing model's.
            cond_tokens:
                (b, num_cond_tokens, dim_cond_token) or None for the unconditional likelihood.
            num_steps:
                Integrator steps over [t_eps, 1].
            method:
                ``"euler"`` (1 velocity eval / step) or ``"heun"`` (2, second order).
            num_probes:
                Hutchinson probes. They share the forward pass, so each extra probe costs one
                extra backward rather than a whole step.
            use_ema:
                Score with the EMA weights. Defaults True to match ``inference_sample_latent``.
            cfg_scale:
                Must be 1.0; see above.
            generator:
                RNG for the probes. Pass a seeded one (e.g. per uid) to get common random
                numbers across the models being compared.
            printout:
                Print per-step progress.

        Returns:
            log_p1:
                (b,), nats for the whole latent.
            log_p1_per_dim:
                (b,), ``log_p1 / (nl * dl)`` -- the usual reportable scale.
            log_p0:
                (b,), the Gaussian prior term at the end of the reverse trajectory.
            div_integral:
                (b,), ``-\\int_0^1 div v dt``, i.e. ``log_p1 - log_p0``.
            log_p1_std:
                (b,), std of ``log_p1`` over the probes (0 when ``num_probes == 1``).
            x0_sq_norm_per_dim:
                (b,), ``||x_0||^2 / (nl * dl)``. A well-behaved sample lands on the Gaussian
                typical set, where this is ~1; a collapsed one maps to atypically small noise.

        Raises:
            NotImplementedError: ``self.mode`` is not flow matching, or ``cfg_scale != 1``.
        """
        mode = getattr(self, "mode", "flow_matching")
        if mode not in ("flow_matching", "e2e", "flow_matching_anchor", "flow_matching_explore"):
            raise NotImplementedError(
                f"compute_latent_log_likelihood needs an instantaneous-velocity model, but this one is "
                f"mode={mode!r}, which predicts an average velocity over an interval. Score with a "
                f"flow-matching checkpoint (e.g. the teacher a mean-flow student was distilled from)."
            )
        if cfg_scale != 1.0:
            raise NotImplementedError(
                f"cfg_scale={cfg_scale} -- a guided velocity field transports an UNNORMALIZED tilted "
                f"density, so its change-of-variables integral is not a log-likelihood. Score at "
                f"cfg_scale=1.0 (the sample itself may still have been drawn with guidance)."
            )
        if method not in ("euler", "heun"):
            raise NotImplementedError(f"compute_latent_log_likelihood supports euler / heun, got {method!r}")

        # Callers may run under `@torch.inference_mode()` (evaluation code does), and an
        # inference tensor can never take part in an autograd graph -- which the VJP below is.
        # Leaving inference mode and cloning is the sanctioned way back to ordinary tensors.
        with torch.inference_mode(False):
            with torch.no_grad():
                x = normalized_latent.detach().clone().float()  # (b, nl, dl)
                cond = None if cond_tokens is None else cond_tokens.detach().clone().float()

            b, nl, dl = x.shape
            device = x.device
            num_dims = nl * dl

            assert dl == self.dim_latent, f"latent dim {dl} != this model's dim_latent {self.dim_latent}"
            assert nl == self.num_latent, f"num latents {nl} != this model's num_latent {self.num_latent}"

            # (num_probes, b, nl, dl) Rademacher. Drawn up front so the whole trajectory reuses
            # them, and so the draw depends only on `generator` (not on the step schedule).
            probes = (
                torch.randint(0, 2, (num_probes, b, nl, dl), generator=generator, device=device, dtype=torch.float32)
                * 2
                - 1
            )

            def velocity_and_div(t_scalar: float, x_t: torch.Tensor):
                """Velocity and its Hutchinson divergence estimate at (t, x_t).

                Args:
                    t_scalar: the time to evaluate at.
                    x_t: (b, nl, dl)

                Returns:
                    v: (b, nl, dl) detached velocity.
                    div: (num_probes, b) per-probe divergence estimates.
                """
                with torch.enable_grad():
                    x_in = x_t.detach().requires_grad_(True)  # (b, nl, dl)
                    t = torch.full((b,), float(t_scalar), device=device, dtype=torch.float32)  # (b,)
                    # `estimate_velocity`, NOT `estimate_velocity_sampling`: the latter is
                    # @torch.no_grad, which would leave nothing to differentiate.
                    v = self.estimate_velocity(
                        t=t,  # (b,)
                        x=x_in,  # (b, nl, dl)
                        cond_tokens=cond,  # (b, num_cond_tokens, dim_cond_token) or None
                        use_ema=use_ema,
                    )  # (b, nl, dl)
                    if not v.any():
                        # A DEAD WEIGHT COPY, and the most dangerous failure this function has:
                        # an identically-zero field integrates to zero divergence, so every
                        # sample comes back with log_p1 == log_p0 == the Gaussian prior. That is
                        # a finite, plausible-looking number that ranks methods by nothing but
                        # the norm of their latent. Seen for real on a multi-trainer's frozen
                        # `generator_anchor`, whose `velocity_estimator_ema` is never populated
                        # (its recorded sampler says use_ema=False) and whose final layer is
                        # still at its zero init.
                        raise RuntimeError(
                            f"the velocity field is identically zero at t={t_scalar:.4f} with "
                            f"use_ema={use_ema}. This weight copy is untrained or unpopulated -- "
                            f"for a frozen teacher unwrapped from a multi-trainer checkpoint the "
                            f"EMA copy usually is. Try use_ema={not use_ema}, or check the "
                            f"checkpoint's recorded sampler."
                        )
                    divs = []
                    for i, eps in enumerate(probes):
                        # grad of <v, eps> wrt x is J^T eps; contracting with eps again gives
                        # eps^T J eps, which is the quadratic form Hutchinson needs (the
                        # transpose is immaterial for a scalar).
                        (jt_eps,) = torch.autograd.grad(
                            outputs=v,
                            inputs=x_in,
                            grad_outputs=eps,  # (b, nl, dl)
                            retain_graph=(i < num_probes - 1),  # one forward feeds every probe
                        )
                        divs.append((jt_eps * eps).flatten(1).sum(-1))  # (b,)
                return v.detach(), torch.stack(divs, dim=0)  # (b, nl, dl), (num_probes, b)

            # From data (t=1) back to noise (t=t_eps), matching the grid the forward sampler
            # uses (`flow_matching_sampling` starts at t_eps, not 0). The remaining [0, t_eps]
            # sliver is treated as exactly Gaussian below.
            ts = torch.linspace(1.0, self.t_eps, num_steps + 1, device=device, dtype=torch.float32)

            # -\int_0^1 div dt: integrating downwards already flips the sign, so this accumulates
            # with a plain +=.
            div_integral = torch.zeros(num_probes, b, device=device, dtype=torch.float32)  # (num_probes, b)
            with torch.autocast(device_type=x.device.type, enabled=False):
                for i in range(num_steps):
                    t0 = ts[i].item()
                    t1 = ts[i + 1].item()
                    dt = t1 - t0  # negative
                    v0, d0 = velocity_and_div(t0, x)
                    if method == "euler":
                        x = x + dt * v0
                        div_integral = div_integral + dt * d0
                    else:
                        v1, d1 = velocity_and_div(t1, x + dt * v0)
                        x = x + dt * 0.5 * (v0 + v1)
                        div_integral = div_integral + dt * 0.5 * (d0 + d1)
                    if printout:
                        print(f"  logp step {i + 1}/{num_steps}: t {t0:.4f} -> {t1:.4f}", flush=True)

            x0_sq_norm = x.flatten(1).pow(2).sum(-1)  # (b,)
            # log N(x0; 0, I) over nl * dl dims. Evaluated at t_eps rather than 0; with
            # t_eps=1e-4 the two differ by ~1e-4 nats/dim, and identically for every model
            # scored on the same grid.
            log_p0 = -0.5 * (x0_sq_norm + num_dims * math.log(2 * math.pi))  # (b,)

            log_p1_per_probe = log_p0.unsqueeze(0) + div_integral  # (num_probes, b)
            log_p1 = log_p1_per_probe.mean(0)  # (b,)
            log_p1_std = log_p1_per_probe.std(0) if num_probes > 1 else torch.zeros_like(log_p1)  # (b,)

            return dict(
                log_p1=log_p1,  # (b,)
                log_p1_per_dim=log_p1 / num_dims,  # (b,)
                log_p0=log_p0,  # (b,)
                div_integral=div_integral.mean(0),  # (b,)
                log_p1_std=log_p1_std,  # (b,)
                x0_sq_norm_per_dim=x0_sq_norm / num_dims,  # (b,)
            )

    @torch.no_grad()
    @torch.compile
    def inference_sample_latent_imf(
        self,
        cond_rgba: torch.Tensor,  # (b, q, h, w, 4rgba) [0, 1] rgb is straight
        ode_num_steps: int = 1,
        use_ema: bool = True,
        H_c2w: torch.Tensor = None,  # (b, q, 4, 4)
        intrinsic: torch.Tensor = None,  # (b, q, 3, 3)
        drop_camera: torch.Tensor = None,  # (b,) bool
    ):
        """
        Sampling a latent given input conditioning using meanflow.

        Args:
            cond_rgba:
                (b, q, h, w, 4rgba) [0, 1], rgb is straight.
            use_ema:
                bool, if True, we use the EMA model
            H_c2w:
                (b, q, 4, 4) camera pose. Required when the model consumes cameras, unless
                every sample is camera-dropped via `drop_camera`.
            intrinsic:
                (b, q, 3, 3) camera intrinsic at the resolution of cond_rgba.
            drop_camera:
                (b,) bool, True for samples whose camera conditioning should be zeroed.

        Returns:
            unnormalized_latent:
                (b, nl, dl)  sampled latent, already unnormalized
        """
        assert cond_rgba.ndim == 5
        b, q, h, w, _4rgb = cond_rgba.shape
        assert _4rgb == 4
        cond_rgba = cond_rgba.to(device=self.device)

        # compute conditioning tokens
        cond_tokens = self.get_image_conditioning(
            straight_rgb=cond_rgba[..., :3],  # (b, q, h, w, 3rgb) [0, 1]
            alpha=cond_rgba[..., 3:4],  # (b, q, h, w, 1) [0, 1]
            H_c2w=H_c2w,  # (b, q, 4, 4) or None
            intrinsic=intrinsic,  # (b, q, 3, 3) or None
            drop_camera=drop_camera,  # (b,) bool or None
            use_ema=use_ema,  # keep the cond side on the same snapshot as the DiT
        )  # (b, num_cond_tokens, d)

        # sample shape latent
        sampled_x = self.imf_sampling(
            x0=torch.randn(b, self.num_latent, self.dim_latent, device=self.device),  # (b, num_latent, dim_latent)
            use_ema=use_ema,
            cfg_scale=1,  # no model trained with cfg yet
            num_steps=ode_num_steps,
            cond_tokens=cond_tokens,  # (b, num_cond_tokens, dim_cond_token)
            method="euler",
        )  # (b, num_latent, dim_latent)

        # map back to the original scale
        # sampled_x = self.unnormalize_latents(sampled_x)  # (b, nl, dl)
        # return dict(
        #     unnormalized_latent=sampled_x,  # (b, num_cond_tokens, d)
        # )

        sampled_dict = self.unnormalize_latents_v2(normalized_latents=sampled_x)

        return dict(
            unnormalized_latent=sampled_dict["feature"],  # (b, nl, d)
            latent_coord=sampled_dict.get("xyz", None),  # (b, nl, 3) or None
        )

    @staticmethod
    def _make_compiled_odeint_fn(
        mlx_model,
        method: str,
        use_cfg: bool,
        mlx_fwd_dtype,
    ):
        """Build a compiled ODE integrator that inlines the model forward pass.

        The returned function contains no ``mx.eval`` calls (the entire ODE
        loop is a single compiled graph) and no ``tqdm`` progress bar.  The
        caller should do a single ``mx.eval`` on the returned result.

        Note: ``compile_mode="full"`` is not compatible with quantized models
        due to an MLX limitation.  Use ``compile_mode="velocity"`` instead.

        Args:
            mlx_model: MLX DiffusionTransformer.
            method: ``"euler"`` or ``"heun"``.
            use_cfg: If True, call ``forward_with_cfg``; otherwise ``__call__``.
            mlx_fwd_dtype: Compute dtype (e.g. ``mx.bfloat16``) or None for f32.

        Returns:
            A compiled function with signature:
              - CFG:    ``(x0, ts, cond, cfg_scale, cond_drop_ids) -> x``
              - no-CFG: ``(x0, ts, cond, cond_drop_ids) -> x``
        """

        def _cast_in(arr):
            if mlx_fwd_dtype is not None and mlx_fwd_dtype != mx.float32:
                return arr.astype(mlx_fwd_dtype)
            return arr

        if method == "euler" and use_cfg:

            @mx.compile
            def _fn(x0, ts, cond, cfg_scale, cond_drop_ids):
                print(f"Compiling ode euler, use_cfg = True", flush=True)
                b = x0.shape[0]
                d_shape = x0.shape[1:]
                if ts.ndim == 1:
                    ts_2d = mx.broadcast_to(ts[None], (b, ts.shape[0]))
                else:
                    ts_2d = ts
                num_steps = ts_2d.shape[-1] - 1
                x = x0.astype(mx.float32)
                for i in range(num_steps):
                    dxdt = mlx_model.forward_with_cfg(
                        tokens=_cast_in(x),
                        t=_cast_in(ts_2d[:, i]),
                        cond=cond,
                        cfg_scale=cfg_scale,
                        cond_drop_ids=cond_drop_ids,
                    ).astype(mx.float32)  # (2b, nl, dl)
                    hi = (ts_2d[:, i + 1] - ts_2d[:, i]).astype(mx.float32).reshape(-1, *([1] * len(d_shape)))
                    x = x + hi * dxdt
                return x

        elif method == "euler" and not use_cfg:

            @mx.compile
            def _fn(x0, ts, cond, cond_drop_ids):
                print(f"Compiling ode euler, use_cfg = False", flush=True)
                b = x0.shape[0]
                d_shape = x0.shape[1:]
                if ts.ndim == 1:
                    ts_2d = mx.broadcast_to(ts[None], (b, ts.shape[0]))
                else:
                    ts_2d = ts
                num_steps = ts_2d.shape[-1] - 1
                x = x0.astype(mx.float32)
                for i in range(num_steps):
                    dxdt = mlx_model(
                        tokens=_cast_in(x),
                        t=_cast_in(ts_2d[:, i]),
                        cond=cond,
                        cond_drop_ids=cond_drop_ids,
                    ).astype(mx.float32)  # (b, nl, dl)
                    hi = (ts_2d[:, i + 1] - ts_2d[:, i]).astype(mx.float32).reshape(-1, *([1] * len(d_shape)))
                    x = x + hi * dxdt
                return x

        elif method == "heun" and use_cfg:

            @mx.compile
            def _fn(x0, ts, cond, cfg_scale, cond_drop_ids):
                print(f"Compiling ode heun, use_cfg = True", flush=True)
                b = x0.shape[0]
                d_shape = x0.shape[1:]
                if ts.ndim == 1:
                    ts_2d = mx.broadcast_to(ts[None], (b, ts.shape[0]))
                else:
                    ts_2d = ts
                num_steps = ts_2d.shape[-1] - 1
                x = x0.astype(mx.float32)
                for i in range(num_steps):
                    dxdt = mlx_model.forward_with_cfg(
                        tokens=_cast_in(x),
                        t=_cast_in(ts_2d[:, i]),
                        cond=cond,
                        cfg_scale=cfg_scale,
                        cond_drop_ids=cond_drop_ids,
                    ).astype(mx.float32)
                    hi = (ts_2d[:, i + 1] - ts_2d[:, i]).astype(mx.float32).reshape(-1, *([1] * len(d_shape)))
                    x_new = x + hi * dxdt
                    t_new = ts_2d[:, i + 1]
                    dxdt_new = mlx_model.forward_with_cfg(
                        tokens=_cast_in(x_new),
                        t=_cast_in(t_new),
                        cond=cond,
                        cfg_scale=cfg_scale,
                        cond_drop_ids=cond_drop_ids,
                    ).astype(mx.float32)
                    x = x + (hi * 0.5) * (dxdt + dxdt_new)
                return x

        elif method == "heun" and not use_cfg:

            @mx.compile
            def _fn(x0, ts, cond, cond_drop_ids):
                print(f"Compiling ode heun, use_cfg = False", flush=True)
                b = x0.shape[0]
                d_shape = x0.shape[1:]
                if ts.ndim == 1:
                    ts_2d = mx.broadcast_to(ts[None], (b, ts.shape[0]))
                else:
                    ts_2d = ts
                num_steps = ts_2d.shape[-1] - 1
                x = x0.astype(mx.float32)
                for i in range(num_steps):
                    dxdt = mlx_model(
                        tokens=_cast_in(x),
                        t=_cast_in(ts_2d[:, i]),
                        cond=cond,
                        cond_drop_ids=cond_drop_ids,
                    ).astype(mx.float32)
                    hi = (ts_2d[:, i + 1] - ts_2d[:, i]).astype(mx.float32).reshape(-1, *([1] * len(d_shape)))
                    x_new = x + hi * dxdt
                    t_new = ts_2d[:, i + 1]
                    dxdt_new = mlx_model(
                        tokens=_cast_in(x_new),
                        t=_cast_in(t_new),
                        cond=cond,
                        cond_drop_ids=cond_drop_ids,
                    ).astype(mx.float32)
                    x = x + (hi * 0.5) * (dxdt + dxdt_new)
                return x

        else:
            raise ValueError(f"Unsupported method for compiled odeint: {method}")

        return _fn

    def _was_trained_with_cond_dropout(self) -> bool:
        """Whether the velocity estimator was trained with random conditioning dropout.

        Used to decide if classifier-free guidance is meaningful at inference. If
        no dropout was applied during training, the model never saw "unconditional"
        inputs, so the CFG interpolation amplifies noise rather than guidance.

        Returns:
            True if the model has a usable unconditional branch.
        """
        if isinstance(self.velocity_estimator, dit_imf.MultiHeadFullSelfDiffusionTransformer):
            # IMF/TVM/AF: dropout is controlled externally by the trainer via cond_drop_mask,
            # configured by optim_config['imf_cond_drop_prob']. The cond_embedder's own
            # cond_drop_prob is hardcoded to 0 in this model family.
            return float(self.optim_config.get("imf_cond_drop_prob", 0.0)) > 0.0
        # Standard DiT: cond_embedder applies dropout internally.
        cond_embedder = getattr(self.velocity_estimator, "cond_embedder", None)
        return cond_embedder is not None and float(cond_embedder.cond_drop_prob) > 0.0

    def _get_or_build_mlx_model(
        self,
        use_ema: bool = True,
        mlx_compute_dtype: T.Optional[str] = None,
        compile_mode: str = "none",
        ode_method: T.Optional[str] = None,
        use_cfg: bool = True,
        quantize_bits: T.Optional[int] = None,
        quantize_group_size: int = 64,
    ):
        """Lazily construct or refresh the MLX velocity estimator.

        Rebuilds when ``use_ema``, ``mlx_compute_dtype``, quantization config,
        or the training step changes.  When ``compile_mode`` is not ``"none"``,
        also builds (or reuses) compiled functions for the requested configuration.

        Args:
            use_ema: If True, use EMA weights; otherwise use the live model weights.
            mlx_compute_dtype: Compute dtype string (``"bfloat16"``, ``"float16"``,
                ``"float32"``, or ``None`` for f32).  When set to a reduced-precision
                dtype, model weights are cast accordingly so that MLX linear ops
                run in that precision — analogous to ``torch.autocast``.
            compile_mode: ``"none"``, ``"velocity"``, or ``"full"``.
            ode_method: ODE method base name (``"euler"`` or ``"heun"``).
                Required when ``compile_mode == "full"``.
            use_cfg: Whether CFG is enabled.  Determines which compiled
                forward / odeint variant to build.
            quantize_bits: Number of bits for affine quantization (4 or 8).
                ``None`` disables quantization.
            quantize_group_size: Group size for quantization (default 64).

        Returns:
            MLX DiffusionTransformer with the requested weights and dtype.
        """
        assert HAS_MLX, "MLX is not installed. Install with: pip install mlx"
        current_step = getattr(self, "global_step", 0)
        need_rebuild = (
            self._velocity_estimator_mlx is None
            or self._mlx_model_step != current_step
            or self._mlx_use_ema != use_ema
            or self._mlx_compute_dtype != mlx_compute_dtype
            or self._mlx_quantize_bits != quantize_bits
            or self._mlx_quantize_group_size != quantize_group_size
        )
        if need_rebuild:
            from lito.mlx.convert import build_mlx_model

            torch_source = self.velocity_estimator_ema.module if use_ema else self.velocity_estimator
            mlx_model = build_mlx_model(torch_source)

            # Step 1: Quantize (before dtype casting — quantize from full precision)
            if quantize_bits is not None:
                import mlx.nn as mlx_nn

                def _quantize_predicate(path, module):
                    """Quantize any layer with to_quantized(); adapt group size for small dims."""
                    if not hasattr(module, "to_quantized"):
                        return False  # skip layers that don't support quantization
                    if hasattr(module, "weight"):  # eg, mlx.nn.Linear
                        in_dim = module.weight.shape[-1]
                        if in_dim % quantize_group_size == 0:
                            return True  # use default group_size
                        # Try smaller valid group sizes
                        for gs in (128, 64, 32):
                            if gs < quantize_group_size and in_dim % gs == 0:
                                return {"group_size": gs, "bits": quantize_bits}
                        return False  # skip — no valid group size
                    return True  # quantizable layer without weight (use defaults)

                print(f"Quantizing MLX with bits: {quantize_bits}, group_size: {quantize_group_size}")
                mlx_nn.quantize(
                    mlx_model,
                    group_size=quantize_group_size,
                    bits=quantize_bits,
                    class_predicate=_quantize_predicate,
                )
                mx.eval(mlx_model.parameters())

            # Step 2: Cast remaining params to compute dtype.
            # Skip uint32 arrays (quantized packed weights).
            _dtype_map = {"bfloat16": mx.bfloat16, "float16": mx.float16, "float32": mx.float32}
            mlx_fwd_dtype = _dtype_map.get(mlx_compute_dtype) if mlx_compute_dtype else None
            if mlx_fwd_dtype is not None and mlx_fwd_dtype != mx.float32:
                import mlx.utils as mlx_utils

                def _cast(x):
                    if isinstance(x, mx.array) and x.dtype != mx.uint32:
                        return x.astype(mlx_fwd_dtype)
                    return x

                mlx_model.update(mlx_utils.tree_map(_cast, mlx_model.parameters()))
                mx.eval(mlx_model.parameters())

            self._velocity_estimator_mlx = mlx_model
            self._mlx_model_step = current_step
            self._mlx_use_ema = use_ema
            self._mlx_compute_dtype = mlx_compute_dtype
            self._mlx_quantize_bits = quantize_bits
            self._mlx_quantize_group_size = quantize_group_size

            # Reset compiled function caches (model changed)
            self._compiled_fwd = None
            self._compiled_fwd_cfg = None
            self._compiled_odeint_fns = {}

        # ---- Lazily build compiled functions for the requested config ----
        if compile_mode != "none":
            mlx_model = self._velocity_estimator_mlx
            _dtype_map = {"bfloat16": mx.bfloat16, "float16": mx.float16, "float32": mx.float32}
            mlx_fwd_dtype = _dtype_map.get(mlx_compute_dtype) if mlx_compute_dtype else None

            def _cast_in(arr):
                if mlx_fwd_dtype is not None and mlx_fwd_dtype != mx.float32:
                    return arr.astype(mlx_fwd_dtype)
                return arr

            # Build the compiled forward function for the requested CFG variant
            if use_cfg and self._compiled_fwd_cfg is None:

                @mx.compile
                def _compiled_fwd_cfg(tokens, t, cond, cfg_scale, cond_drop_ids):
                    print("Compiling mlx_model.forward_with_cfg", flush=True)
                    return mlx_model.forward_with_cfg(
                        tokens=_cast_in(tokens),
                        t=_cast_in(t),
                        cond=cond,
                        cfg_scale=cfg_scale,
                        cond_drop_ids=cond_drop_ids,
                    ).astype(mx.float32)

                self._compiled_fwd_cfg = _compiled_fwd_cfg

            if not use_cfg and self._compiled_fwd is None:

                @mx.compile
                def _compiled_fwd(tokens, t, cond, cond_drop_ids):
                    print("Compiling mlx_model.forward", flush=True)
                    return mlx_model(
                        tokens=_cast_in(tokens), t=_cast_in(t), cond=cond, cond_drop_ids=cond_drop_ids
                    ).astype(mx.float32)

                self._compiled_fwd = _compiled_fwd

            # Build the compiled odeint function for the specific (method, cfg) combo
            if compile_mode == "full":
                if quantize_bits is not None:
                    raise ValueError(
                        "compile_mode='full' is not compatible with quantized models "
                        "(MLX limitation). Use compile_mode='velocity' with quantization."
                    )
                assert ode_method is not None, "ode_method required for compile_mode='full'"
                key = (ode_method, use_cfg)
                if key not in self._compiled_odeint_fns:
                    self._compiled_odeint_fns[key] = self._make_compiled_odeint_fn(
                        mlx_model, ode_method, use_cfg, mlx_fwd_dtype
                    )

        return self._velocity_estimator_mlx

    def _get_or_build_mlx_dino(
        self,
        target_ph: int,
        target_pw: int,
        mlx_compute_dtype: T.Optional[str] = None,
    ):
        """Lazily construct or refresh the MLX patch_encoder (SpatialDinov2).

        The MLX wrapper bakes the positional embedding for one specific
        ``(target_ph, target_pw)`` grid, so the cache invalidates when the
        target grid changes (in addition to the usual step / dtype keys).

        Args:
            target_ph: Patch grid height (= resized_h / patch_size).
            target_pw: Patch grid width (= resized_w / patch_size).
            mlx_compute_dtype: ``"bfloat16"`` / ``"float16"`` / ``"float32"`` / None.
                Casts the loaded params to that dtype so MLX matmuls run there.

        Returns:
            MLXSpatialDinov2 with weights loaded and parameters cast.
        """
        assert HAS_MLX, "MLX is not installed. Install with: pip install mlx"
        current_step = getattr(self, "global_step", 0)
        need_rebuild = (
            self._patch_encoder_mlx is None
            or self._mlx_dino_step != current_step
            or self._mlx_dino_compute_dtype != mlx_compute_dtype
            or self._mlx_dino_target_ph != target_ph
            or self._mlx_dino_target_pw != target_pw
        )
        if need_rebuild:
            from lito.mlx.convert_spatial_dino import build_mlx_spatial_dino

            mlx_model = build_mlx_spatial_dino(self.patch_encoder, target_ph=target_ph, target_pw=target_pw)

            _dtype_map = {"bfloat16": mx.bfloat16, "float16": mx.float16, "float32": mx.float32}
            mlx_fwd_dtype = _dtype_map.get(mlx_compute_dtype) if mlx_compute_dtype else None
            if mlx_fwd_dtype is not None and mlx_fwd_dtype != mx.float32:
                import mlx.utils as mlx_utils

                def _cast(x):
                    if isinstance(x, mx.array) and x.dtype != mx.uint32:
                        return x.astype(mlx_fwd_dtype)
                    return x

                mlx_model.update(mlx_utils.tree_map(_cast, mlx_model.parameters()))
                mx.eval(mlx_model.parameters())

            self._patch_encoder_mlx = mlx_model
            self._mlx_dino_step = current_step
            self._mlx_dino_compute_dtype = mlx_compute_dtype
            self._mlx_dino_target_ph = target_ph
            self._mlx_dino_target_pw = target_pw

        return self._patch_encoder_mlx

    @torch.no_grad()
    def inference_get_image_conditioning_mlx(
        self,
        straight_rgb: torch.Tensor,  # (b, q, h, w, 3rgb) [0, 1]
        alpha: torch.Tensor,  # (b, q, h, w, 1) [0, 1]
        H_c2w: torch.Tensor = None,  # (b, q, 4, 4)
        intrinsic: torch.Tensor = None,  # (b, q, 3, 3)
        drop_camera: torch.Tensor = None,  # (b,) bool
        mlx_compute_dtype: T.Optional[str] = "float32",
        use_ema: bool = False,
    ) -> "mx.array":
        """Compute image conditioning tokens via the MLX patch_encoder.

        Mirrors ``get_image_conditioning`` but runs the SpatialDinov2 forward
        on Apple Silicon via MLX. Resize still happens in PyTorch (MLX has no
        bilinear interpolate); only the actual encoder forward runs in MLX. The
        per-pixel plucker is likewise built and resized in torch, for the same reason.
        Returns an ``mx.array`` directly so the caller can skip the
        torch→numpy→MLX round-trip.
        Args:
            straight_rgb: (b, q, h, w, 3) [0, 1], straight RGB (not premultiplied).
            alpha: (b, q, h, w, 1) [0, 1].
            H_c2w: (b, q, 4, 4) camera pose in world coordinates. Required when the
                patch encoder was built with an ``append_patch_center_*`` flag or with
                ``"plucker"`` among its learnable input types.
            intrinsic: (b, q, 3, 3) camera intrinsic at the resolution of
                ``straight_rgb``. Rescaled here by ``resize_input`` alongside the
                images, because the MLX encoder has no ``resize_input`` of its own.
            drop_camera: (b,) bool, True for samples whose camera-derived conditioning
                should be zeroed. Per sample, shared across the sample's q views.
                None drops nothing. Use this to build the unconditional branch of CFG
                for a camera-conditioned checkpoint.
            mlx_compute_dtype: Compute dtype for the MLX forward (params cast,
                inputs cast). Default ``"float32"`` — DINOv2 + non-affine
                LayerNorm are sensitive to fp16 underflow at 24 blocks.
            use_ema: read the EMA copy of ``view_idx_embed``. Inert when the model has no
                view embedding. Matches ``get_image_conditioning``.

        Returns:
            cond_tokens: ``(b, q * (num_extra + ph*pw), d)`` MLX array.
        """
        assert HAS_MLX, "MLX is not installed. Install with: pip install mlx"

        b, q, h, w, _3rgb = straight_rgb.shape
        assert _3rgb == 3, straight_rgb.shape

        needs_camera = self.patch_encoder.uses_camera
        if needs_camera:
            assert H_c2w is not None and intrinsic is not None, (
                "patch_encoder uses camera-derived features, so H_c2w and intrinsic are required"
            )
            assert H_c2w.shape == (b, q, 4, 4), H_c2w.shape
            assert intrinsic.shape == (b, q, 3, 3), intrinsic.shape
        if drop_camera is not None:
            assert drop_camera.shape == (b,), f"{drop_camera.shape} != {(b,)}"

        # Premultiply + NCHW reshape (matches torch get_image_conditioning).
        premultiplied_rgb = (straight_rgb * alpha).permute(0, 1, 4, 2, 3)  # (b, q, 3, h, w)
        alpha_chw = alpha.permute(0, 1, 4, 2, 3)  # (b, q, 1, h, w)

        # ---- Resize in PyTorch using the existing patch_encoder logic ----
        # resize_input expects (b_flat, c, h, w); flatten leading dims to match.
        # No plucker goes in: the encoder builds its own from the RESCALED intrinsic on
        # the target grid, exactly as torch SpatialDinov2.forward now does. Handing one
        # in here would route it through the bilinear and diverge from the torch path.
        rgb_flat = premultiplied_rgb.reshape(b * q, 3, h, w)
        alpha_flat = alpha_chw.reshape(b * q, 1, h, w)
        resized = self.patch_encoder.resize_input(
            premultiplied_rgb=rgb_flat,
            xyz_w=None,
            plucker=None,
            alpha=alpha_flat,
            intrinsic=intrinsic.reshape(b * q, 3, 3) if intrinsic is not None else None,
        )
        rgb_resized = resized["premultiplied_rgb"]  # (b*q, 3, h_t, w_t)
        alpha_resized = resized["alpha"]  # (b*q, 1, h_t, w_t)
        intrinsic_resized = resized["intrinsic"]  # (b*q, 3, 3) at (h_t, w_t) or None
        h_t, w_t = rgb_resized.shape[-2], rgb_resized.shape[-1]

        patch_size = self.patch_encoder.dinov2_model.patch_size
        assert h_t % patch_size == 0 and w_t % patch_size == 0, (h_t, w_t, patch_size)
        target_ph = h_t // patch_size
        target_pw = w_t // patch_size

        # ---- Build / fetch MLX patch_encoder ----
        mlx_patch_encoder = self._get_or_build_mlx_dino(
            target_ph=target_ph,
            target_pw=target_pw,
            mlx_compute_dtype=mlx_compute_dtype,
        )

        # ---- Convert resized inputs to MLX, restore (b, q, ...) leading dims ----
        rgb_mx = mx.array(rgb_resized.detach().cpu().float().numpy()).reshape(b, q, 3, h_t, w_t)
        alpha_mx = mx.array(alpha_resized.detach().cpu().float().numpy()).reshape(b, q, 1, h_t, w_t)

        _dtype_map = {"bfloat16": mx.bfloat16, "float16": mx.float16, "float32": mx.float32}
        mlx_fwd_dtype = _dtype_map.get(mlx_compute_dtype) if mlx_compute_dtype else None
        if mlx_fwd_dtype is not None and mlx_fwd_dtype != mx.float32:
            rgb_mx = rgb_mx.astype(mlx_fwd_dtype)
            alpha_mx = alpha_mx.astype(mlx_fwd_dtype)

        # Camera stays float32 regardless of mlx_compute_dtype — the ray helpers compute in
        # fp32 to match torch's disable_tf32_and_autocast, so casting down here would only
        # throw away precision before the plucker cross product. The RESCALED intrinsic is
        # what goes over, since the encoder builds its rays on the post-resize grid.
        H_c2w_mx = None
        intrinsic_mx = None
        if needs_camera:
            H_c2w_mx = mx.array(H_c2w.detach().cpu().float().numpy()).reshape(b, q, 4, 4)
            intrinsic_mx = mx.array(intrinsic_resized.detach().cpu().float().numpy()).reshape(b, q, 3, 3)

        # (b, 1) so one decision covers all q views of a sample, matching the torch path.
        drop_camera_mx = None
        if drop_camera is not None:
            drop_camera_mx = mx.array(drop_camera.detach().cpu().numpy()).reshape(b, 1)  # (b, 1) bool

        # ---- MLX forward ----
        out_dict = mlx_patch_encoder(
            premultiplied_rgb=rgb_mx,
            alpha=alpha_mx,
            plucker=None,  # built inside, from intrinsic_mx at (h_t, w_t)
            H_c2w=H_c2w_mx,
            intrinsic=intrinsic_mx,
            drop_camera=drop_camera_mx,
        )
        cond_feature = out_dict["out_tokens"]  # (b, q, n_extra + ph*pw, d)

        if self.view_idx_embed is not None:
            # Mirror the torch per-view bias. fp32 regardless of mlx_compute_dtype: the
            # table is tiny and matching torch matters more than the dtype.
            assert q <= self.view_idx_embed.num_embeddings, (
                f"q={q} exceeds view_idx_embed table size {self.view_idx_embed.num_embeddings}"
            )
            embed_module = self.view_idx_embed_ema.module if use_ema else self.view_idx_embed
            view_emb = embed_module.weight[:q].detach().cpu().float().numpy()  # (q, d)
            view_emb_mx = mx.array(view_emb).reshape(1, q, 1, -1)  # (1, q, 1, d)
            cond_feature = cond_feature.astype(mx.float32) + view_emb_mx  # (b, q, n_extra + phpw, d)

        _b, _q, _ntoken_per_view, d = cond_feature.shape
        cond_feature = cond_feature.reshape(b, q * _ntoken_per_view, d)  # (b, num_tokens, d)
        cond_feature = cond_feature.astype(mx.float32)  # match torch path's float32 contract
        mx.eval(cond_feature)
        return cond_feature  # (b, num_tokens, d)

    @torch.no_grad()
    def inference_sample_latent_mlx(
        self,
        cond_rgba: torch.Tensor,  # (b, q, h, w, 4rgba) [0, 1] rgb is straight
        ode_sampling_method: str = "heun",
        ode_num_steps: int = 20,
        cfg_scale: float = 3.0,
        use_ema: bool = True,
        mlx_compute_dtype: T.Optional[str] = "bfloat16",
        compile_mode: str = "none",
        quantize_bits: T.Optional[int] = None,
        quantize_group_size: int = 64,
        use_mlx_dino: bool = False,
        mlx_dino_compute_dtype: T.Optional[str] = "float32",
    ):
        """Sample a latent using MLX on Apple Silicon.

        Same interface as ``inference_sample_latent``.  Image conditioning
        is computed in PyTorch (runs once); the ODE sampling loop runs
        entirely in MLX.

        Args:
            cond_rgba: Conditioning RGBA image. (b, q, h, w, 4) [0, 1], straight RGB.
            ode_sampling_method: ODE solver method ("euler", "heun", "heun_<alpha>").
            ode_num_steps: Number of ODE steps.
            cfg_scale: Classifier-free guidance scale.
            use_ema: Whether to use EMA model weights.
            mlx_compute_dtype: Compute dtype for the MLX forward pass.
                Use ``"bfloat16"`` (default) to match CUDA ``torch.autocast(bf16)``
                behaviour, ``"float16"`` for half-precision, or ``None`` / ``"float32"``
                for full precision.
            compile_mode: Compilation strategy for the MLX forward pass.
                ``"none"`` — no compilation (default, current behaviour).
                ``"velocity"`` — compile the model forward pass only; ODE loop
                still calls ``mx.eval`` per step.
                ``"full"`` — compile the entire ODE loop into a single graph;
                single ``mx.eval`` at the end.  First call is slower (trace +
                compile), subsequent calls with the same shapes reuse the cache.
                Note: ``"full"`` mode has no ``tqdm`` progress bar.
            quantize_bits: Affine quantization bit-width (4 or 8).
                ``None`` disables quantization (default).
            quantize_group_size: Group size for quantization (default 64).
            use_mlx_dino: If True, run the patch_encoder via MLX (skips the
                PyTorch DINO forward + numpy round-trip). Default False
                preserves the original behaviour.
            mlx_dino_compute_dtype: Compute dtype for the MLX patch_encoder
                when ``use_mlx_dino=True``. Default ``"float32"`` — DINOv2's
                non-affine LayerNorm + 24-block depth makes fp16/bf16
                accumulation noisy.

        Returns:
            Dict with ``unnormalized_latent``: (b, nl, dl) sampled latent.
        """
        assert HAS_MLX, "MLX is not installed. Install with: pip install mlx"
        assert compile_mode in ("none", "velocity", "full"), f"Unknown compile_mode: {compile_mode}"
        from lito.mlx.flow.path import LinearPath as MLXLinearPath
        from lito.mlx.odelibs import ode_solvers as mlx_ode_solvers

        assert cond_rgba.ndim == 5
        b, q, h, w, _4rgb = cond_rgba.shape
        assert _4rgb == 4
        cond_rgba = cond_rgba.to(device=self.device)

        # ---- Step 1: Image conditioning ----
        if use_mlx_dino:
            cond_tokens_mx = self.inference_get_image_conditioning_mlx(
                straight_rgb=cond_rgba[..., :3],  # (b, q, h, w, 3rgb) [0, 1]
                alpha=cond_rgba[..., 3:4],  # (b, q, h, w, 1) [0, 1]
                mlx_compute_dtype=mlx_dino_compute_dtype,
                use_ema=use_ema,  # keep the view embedding on the same snapshot as the DiT
            )  # (b, num_cond_tokens, d) — already mx.array fp32
        else:
            with torch.autocast(device_type=self.device.type, dtype=torch.float16, enabled=True):
                cond_tokens = self.get_image_conditioning(
                    straight_rgb=cond_rgba[..., :3],  # (b, q, h, w, 3rgb) [0, 1]
                    alpha=cond_rgba[..., 3:4],  # (b, q, h, w, 1) [0, 1]
                    use_ema=use_ema,  # keep the view embedding on the same snapshot as the DiT
                )  # (b, num_cond_tokens, d)

            # ---- Step 2: Convert to MLX ----
            cond_tokens_mx = mx.array(cond_tokens.detach().cpu().float().numpy())  # (b, num_cond_tokens, d)

        # ---- Step 2b: CFG validity check ----
        # If the model wasn't trained with random conditioning dropout, CFG produces nonsense
        # (the "unconditional" branch was never trained). Silently fall back to cfg_scale=1.0.
        if cfg_scale > 1.0 and not self._was_trained_with_cond_dropout():
            print(
                f"[inference_sample_latent_mlx] cfg_scale={cfg_scale} requested but model was not "
                f"trained with conditioning dropout — falling back to cfg_scale=1.0",
                flush=True,
            )
            cfg_scale = 1.0

        # ---- Step 3: Build / fetch MLX model (with dtype casting + compiled fns) ----
        is_imf_model = isinstance(self.velocity_estimator, dit_imf.MultiHeadFullSelfDiffusionTransformer)
        use_cfg = cfg_scale > 1.0
        ode_method_base = "heun" if ode_sampling_method.startswith("heun") else "euler"
        # IMF model uses an entirely different forward signature; existing compile cache is dit-shaped.
        # Force compile_mode='none' and build closures inline below.
        effective_compile_mode = "none" if is_imf_model else compile_mode
        if is_imf_model and compile_mode != "none":
            print(
                f"[inference_sample_latent_mlx] compile_mode={compile_mode!r} not supported for IMF/AF/TVM "
                f"models in flow_matching path — using 'none'",
                flush=True,
            )
        mlx_model = self._get_or_build_mlx_model(
            use_ema=use_ema,
            mlx_compute_dtype=mlx_compute_dtype,
            compile_mode=effective_compile_mode,
            ode_method=ode_method_base if effective_compile_mode == "full" else None,
            use_cfg=use_cfg,
            quantize_bits=quantize_bits,
            quantize_group_size=quantize_group_size,
        )

        # Resolve the compute dtype for input casting
        _dtype_map = {"bfloat16": mx.bfloat16, "float16": mx.float16, "float32": mx.float32}
        mlx_fwd_dtype = _dtype_map.get(mlx_compute_dtype) if mlx_compute_dtype else None

        # ---- Step 4: Generate initial noise in MLX ----
        x0 = mx.random.normal(shape=(b, self.num_latent, self.dim_latent))  # (b, nl, dl)

        # ---- Step 5: Setup CFG ----
        # Cast conditioning tokens to match compute dtype
        if mlx_fwd_dtype is not None and mlx_fwd_dtype != mx.float32:
            cond_tokens_mx = cond_tokens_mx.astype(mlx_fwd_dtype)

        if use_cfg:
            n = b
            x0 = mx.concatenate([x0, x0], axis=0)  # (2b, nl, dl)
            cond_tokens_mx = mx.concatenate([cond_tokens_mx, cond_tokens_mx], axis=0)  # (2b, m, d)
            drop_ids_1 = mx.zeros((n,), dtype=mx.bool_)
            drop_ids_2 = mx.ones((n,), dtype=mx.bool_)
            cond_drop_ids = mx.concatenate([drop_ids_1, drop_ids_2], axis=0)  # (2b,)
        else:
            cond_drop_ids = None

        # ---- Step 6: Construct velocity function ----
        velocity_fn = None  # only used by "none" and "velocity" modes

        def _cast_in(arr):
            if mlx_fwd_dtype is not None and mlx_fwd_dtype != mx.float32:
                return arr.astype(mlx_fwd_dtype)
            return arr

        if is_imf_model:
            # IMF/TVM/AF model: call with t_start = t_end = t to get instantaneous velocity.
            # modality_idxs=[0] matches "from_u" mode (AF default).
            if use_cfg:

                def velocity_fn(t_val, x_val):
                    outs = mlx_model.forward_with_cfg(
                        tokens=_cast_in(x_val),
                        t_start=_cast_in(t_val),
                        t_end=_cast_in(t_val),
                        cfg_scale=cfg_scale,
                        cond=cond_tokens_mx,
                        cond_drop_mask=cond_drop_ids,
                        modality_idxs=[0],
                    )
                    return outs[0].astype(mx.float32)
            else:

                def velocity_fn(t_val, x_val):
                    outs = mlx_model(
                        tokens=_cast_in(x_val),
                        t_start=_cast_in(t_val),
                        t_end=_cast_in(t_val),
                        cond=cond_tokens_mx,
                        cond_drop_mask=None,
                        modality_idxs=[0],
                    )
                    return outs[0].astype(mx.float32)

        elif compile_mode == "none":
            # Uncompiled closures (original behaviour)
            if use_cfg:

                def velocity_fn(t_val, x_val):
                    return mlx_model.forward_with_cfg(
                        tokens=_cast_in(x_val),
                        t=_cast_in(t_val),
                        cond=cond_tokens_mx,
                        cfg_scale=cfg_scale,
                        cond_drop_ids=cond_drop_ids,
                    ).astype(mx.float32)
            else:

                def velocity_fn(t_val, x_val):
                    return mlx_model(
                        tokens=_cast_in(x_val),
                        t=_cast_in(t_val),
                        cond=cond_tokens_mx,
                        cond_drop_ids=cond_drop_ids,
                    ).astype(mx.float32)

        elif compile_mode == "velocity":
            # Thin wrapper calling cached compiled forward (no re-trace per call).
            # Casting is inside the compiled function.
            if use_cfg:

                def velocity_fn(t_val, x_val):
                    return self._compiled_fwd_cfg(x_val, t_val, cond_tokens_mx, cfg_scale, cond_drop_ids)
            else:

                def velocity_fn(t_val, x_val):
                    return self._compiled_fwd(x_val, t_val, cond_tokens_mx, cond_drop_ids)

        elif compile_mode == "full":
            pass
        else:
            raise NotImplementedError(compile_mode)

        # ---- Step 7: Construct timesteps in MLX ----
        # ode_num_steps + 1 POINTS gives ode_num_steps STEPS, matching the torch samplers.
        # The compiled variants read `num_steps = ts_2d.shape[-1] - 1` off `ts`, so they
        # follow from here.
        if ode_sampling_method == "euler":
            ts = mx.linspace(self.t_eps, 1.0, ode_num_steps + 1)
        elif ode_sampling_method == "heun":
            ts = mx.linspace(self.t_eps, 1.0, ode_num_steps + 1)
        elif ode_sampling_method.startswith("heun_"):
            a = float(ode_sampling_method.split("heun_", 1)[1])
            mlx_path = MLXLinearPath()
            s_max, _ = mlx_path.compute_sigma_t(mx.array(0.0))
            s_min, _ = mlx_path.compute_sigma_t(mx.array(1.0))
            s_max_val = float(s_max)
            s_min_val = float(s_min)
            N = ode_num_steps + 1  # N points -> N - 1 steps; also keeps i / (N - 1) defined
            stds = mx.array(
                [
                    (s_max_val ** (1 / a) + i / (N - 1) * (s_min_val ** (1 / a) - s_max_val ** (1 / a))) ** a
                    for i in range(N)
                ]
            )
            ts = mlx_path.compute_t(stds)
        else:
            ts = mx.linspace(self.t_eps, 1.0, ode_num_steps + 1)

        # ---- Step 8: ODE sampling in MLX ----
        if compile_mode == "full":
            # Entire ODE loop is compiled — no mx.eval per step, no tqdm.
            compiled_fn = self._compiled_odeint_fns[(ode_method_base, use_cfg)]
            if use_cfg:
                sampled_x = compiled_fn(x0, ts, cond_tokens_mx, cfg_scale, cond_drop_ids)
            else:
                sampled_x = compiled_fn(x0, ts, cond_tokens_mx, cond_drop_ids)
            mx.eval(sampled_x)  # single eval for the entire ODE solve
        else:
            # "none" or "velocity" — ODE solver with mx.eval per step
            sampled_x = mlx_ode_solvers.odeint(
                func=velocity_fn,
                x0=x0,
                ts=ts,
                method=ode_sampling_method,
            )  # (2b or b, nl, dl)

        if use_cfg:
            mid = sampled_x.shape[0] // 2
            sampled_x = sampled_x[:mid]  # (b, nl, dl)

        # ---- Step 9: Convert back to PyTorch ----
        sampled_x_torch = torch.from_numpy(np.array(sampled_x)).to(
            device=self.device, dtype=torch.float32
        )  # (b, nl, dl)

        # ---- Step 10: Unnormalize ----
        # sampled_x_torch = self.unnormalize_latents(sampled_x_torch)  # (b, nl, dl)
        #
        # return dict(
        #     unnormalized_latent=sampled_x_torch,  # (b, nl, dl)
        # )

        sampled_dict = self.unnormalize_latents_v2(normalized_latents=sampled_x_torch)

        return dict(
            unnormalized_latent=sampled_dict["feature"],  # (b, nl, d)
            latent_coord=sampled_dict.get("xyz", None),  # (b, nl, 3) or None
        )

    @torch.no_grad()
    def inference_sample_latent_imf_mlx(
        self,
        cond_rgba: torch.Tensor,  # (b, q, h, w, 4rgba) [0, 1] rgb is straight
        ode_num_steps: int = 1,
        cfg_scale: float = 1.0,
        cfg_start_time: float = 0.0,
        cfg_end_time: float = 1.0,
        use_ema: bool = True,
        mlx_compute_dtype: T.Optional[str] = "bfloat16",
        quantize_bits: T.Optional[int] = None,
        quantize_group_size: int = 64,
        use_mlx_dino: bool = False,
        mlx_dino_compute_dtype: T.Optional[str] = "float32",
    ):
        """Sample a latent using MLX with the dit_imf (mean-flow) model.

        Mirrors ``inference_sample_latent_imf``: image conditioning runs once
        in PyTorch (DINO), then ``num_steps`` Euler updates with mean velocity
        (``t_start != t_end``) run entirely in MLX. Uses the first modality head.

        Args:
            cond_rgba: Conditioning RGBA. (b, q, h, w, 4) [0, 1], straight RGB.
            ode_num_steps: Number of Euler steps (typically 1 for IMF/AF).
            cfg_scale: Distilled CFG scale (>= 1). Only used if the model was
                trained with ``use_cfg_scale=True``.
            cfg_start_time: Distilled CFG interval start. Only used if the model
                was trained with ``use_cfg_start_time=True``.
            cfg_end_time: Distilled CFG interval end. Only used if the model
                was trained with ``use_cfg_end_time=True``.
            use_ema: Whether to use EMA weights.
            mlx_compute_dtype: ``"bfloat16"`` (default) / ``"float16"`` / ``"float32"``.
            quantize_bits: Affine quantization bit-width (4 or 8). None disables.
            quantize_group_size: Quantization group size.
            use_mlx_dino: If True, run the patch_encoder via MLX. Default False.
            mlx_dino_compute_dtype: Compute dtype for the MLX patch_encoder
                when ``use_mlx_dino=True``. Default ``"float32"``.

        Returns:
            Dict with ``unnormalized_latent``: (b, nl, dl).
        """
        assert HAS_MLX, "MLX is not installed. Install with: pip install mlx"
        assert isinstance(self.velocity_estimator, dit_imf.MultiHeadFullSelfDiffusionTransformer), (
            f"velocity_estimator is {type(self.velocity_estimator).__name__}; "
            f"use inference_sample_latent_mlx() for flow-matching models."
        )
        assert cond_rgba.ndim == 5
        b, q, h, w, _4rgb = cond_rgba.shape
        assert _4rgb == 4
        cond_rgba = cond_rgba.to(device=self.device)

        # ---- Step 1: DINO conditioning ----
        if use_mlx_dino:
            cond_tokens_mx = self.inference_get_image_conditioning_mlx(
                straight_rgb=cond_rgba[..., :3],  # (b, q, h, w, 3rgb) [0, 1]
                alpha=cond_rgba[..., 3:4],  # (b, q, h, w, 1) [0, 1]
                mlx_compute_dtype=mlx_dino_compute_dtype,
                use_ema=use_ema,  # keep the view embedding on the same snapshot as the DiT
            )  # (b, m, d)
        else:
            with torch.autocast(device_type=self.device.type, dtype=torch.float16, enabled=True):
                cond_tokens = self.get_image_conditioning(
                    straight_rgb=cond_rgba[..., :3],  # (b, q, h, w, 3rgb) [0, 1]
                    alpha=cond_rgba[..., 3:4],  # (b, q, h, w, 1) [0, 1]
                    use_ema=use_ema,  # keep the view embedding on the same snapshot as the DiT
                )  # (b, num_cond_tokens, d)

            # ---- Step 2: Convert to MLX ----
            cond_tokens_mx = mx.array(cond_tokens.detach().cpu().float().numpy())  # (b, m, d)

        # ---- Step 3: Build / fetch MLX model ----
        mlx_model = self._get_or_build_mlx_model(
            use_ema=use_ema,
            mlx_compute_dtype=mlx_compute_dtype,
            compile_mode="none",
            ode_method=None,
            use_cfg=False,  # dit_imf forward doesn't double-batch for CFG
            quantize_bits=quantize_bits,
            quantize_group_size=quantize_group_size,
        )

        _dtype_map = {"bfloat16": mx.bfloat16, "float16": mx.float16, "float32": mx.float32}
        mlx_fwd_dtype = _dtype_map.get(mlx_compute_dtype) if mlx_compute_dtype else None

        def _cast_in(arr):
            if mlx_fwd_dtype is not None and mlx_fwd_dtype != mx.float32:
                return arr.astype(mlx_fwd_dtype)
            return arr

        # Cast cond tokens once.
        cond_tokens_mx = _cast_in(cond_tokens_mx)

        # ---- Step 4: Initial noise ----
        x = mx.random.normal(shape=(b, self.num_latent, self.dim_latent))  # (b, nl, dl), float32

        # ---- Step 5: Per-batch CFG vectors (always passed; consumed only if model was trained with them) ----
        cfg_scale_t = mx.full((b,), float(cfg_scale))
        cfg_start_t = mx.full((b,), float(cfg_start_time))
        cfg_end_t = mx.full((b,), float(cfg_end_time))

        # ---- Step 6: Timesteps ----
        # num_steps + 1 POINTS gives num_steps STEPS -- deliberate, and the shared convention.
        ts = mx.linspace(self.t_eps, 1.0, ode_num_steps + 1)  # (num_steps + 1,)
        mx.eval(ts)  # materialize so per-step indexing is cheap

        # ---- Step 7: Mean-flow Euler loop ----
        for i in range(ode_num_steps):
            t_start = mx.broadcast_to(ts[i], (b,))  # (b,)
            t_end = mx.broadcast_to(ts[i + 1], (b,))

            outs = mlx_model(
                tokens=_cast_in(x),
                t_start=t_start,
                t_end=t_end,
                cfg_scale=cfg_scale_t,
                cfg_start_time=cfg_start_t,
                cfg_end_time=cfg_end_t,
                cond=cond_tokens_mx,
                cond_drop_mask=None,
                modality_idxs=[0],
            )
            u = outs[0].astype(mx.float32)  # (b, nl, dl)
            h_step = (t_end - t_start).astype(mx.float32).reshape(b, 1, 1)  # (b, 1, 1)
            x = x + h_step * u
            mx.eval(x)  # bound lazy graph per step

        # ---- Step 8: Back to PyTorch ----
        sampled_x_torch = torch.from_numpy(np.array(x)).to(device=self.device, dtype=torch.float32)  # (b, nl, dl)

        # ---- Step 9: Unnormalize ----
        # sampled_x_torch = self.unnormalize_latents(sampled_x_torch)  # (b, nl, dl)

        # return dict(
        #     unnormalized_latent=sampled_x_torch,  # (b, nl, dl)
        # )

        sampled_dict = self.unnormalize_latents_v2(normalized_latents=sampled_x_torch)

        return dict(
            unnormalized_latent=sampled_dict["feature"],  # (b, nl, d)
            latent_coord=sampled_dict.get("xyz", None),  # (b, nl, 3) or None
        )

    def on_train_epoch_start(self) -> None:
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

        # reset dataset
        # print(f'(rank {self.global_rank}) reset dataset', flush=True)
        try:
            dset = self.trainer.train_dataloader.dataset
            dset.reset()
        except Exception:
            pass

    def on_train_start(self):
        super().on_train_start()
        import torch.distributed as dist

        if dist.is_initialized():
            print(f"[backend] dist.backend={dist.get_backend()} world_size={dist.get_world_size()}")

        print(f"\n\n\n[device-scan] lightning device: {self.device}")
        for name, module in self.named_modules():
            devs = set()
            for p in module.parameters(recurse=False):
                devs.add(str(p.device))
            for b in module.buffers(recurse=False):
                devs.add(str(b.device))
            if any("cpu" in d for d in devs):
                print(f"[device-scan] CPU module: {name!r} devices={devs}")
            else:
                pass
                # print(f"[device-scan] {name} on gpu!")

    # def on_after_backward(self):
    #     print(f'finding unused parameters..', flush=True)
    #     unused_params = []
    #     for name, param in self.named_parameters():
    #         if param.grad is None and param.requires_grad:
    #             unused_params.append(name)
    #     if unused_params:
    #         print(f"Unused parameters after backward pass: {unused_params}")

    # def on_after_backward(self):
    #     # debug
    #     gc.collect()
    #     if torch.cuda.is_available():
    #         torch.cuda.empty_cache()
    #     # end debug

    def on_train_batch_end(
        self,
        outputs: T.Union[torch.Tensor, T.Mapping[str, T.Any], None],
        batch: T.Any,
        batch_idx: int,
    ):
        # get batch size
        if isinstance(batch, dict):
            batch_size = batch["point_xyz_w"].shape[0]
        elif isinstance(batch, (list, tuple)):
            batch_size = len(batch)
        else:
            raise NotImplementedError

        # log learning rate
        optimizer = self.optimizers()
        self.log(
            "hparams/lr",
            optimizer.param_groups[0]["lr"],
            on_epoch=False,
            on_step=True,
            logger=True,
            prog_bar=True,
            rank_zero_only=True,
            batch_size=batch_size,
        )

        # # debug
        # gc.collect()
        # if torch.cuda.is_available():
        #     torch.cuda.empty_cache()
        # # end debug

    def compute_img_conditioning(
        self,
        img: torch.Tensor,  # (b, q, 3rgb, h, w)
        H_c2w: torch.Tensor,  # (b, q, 4, 4)
        intrinsic: torch.Tensor,  # (b, q, 3, 3)
    ) -> torch.Tensor:
        """
        Compute the image conditioning tokens

        Args:
            img:
                (b, q, 3rgb, h, w)
            H_c2w:
                (b, q, 4, 4)
            intrinsic:
                (b, q, 3, 3)

        Returns:
            cond_tokens:
                (b, num_cond_tokens, dim_cond_token)
        """

        cond_tokens_info = self.extract_raypatch_tokens_from_img(
            img=img,  # (b, q, 3rgb, h, w)
            H_c2w=H_c2w,  # (b, q, 4, 4)
            intrinsic=intrinsic,  # (b, q, 3, 3)
            min_num_views=-1,
            max_num_tokens=-1,
        )
        cond_tokens = cond_tokens_info["patch_feature"]  # (b, num_cond_tokens, dim_cond_token)

        if self.debug:
            assert cond_tokens.isfinite().all(), f"nan: {cond_tokens.isnan().any()}, inf: {cond_tokens.isinf().any()}"

        return cond_tokens

    def get_tokenizer_unnormalized_latent(
        self,
        xyz_w: torch.Tensor,  # (b, n, 3)
        rgb: torch.Tensor,  # (b, n, 3) [0, 1]
        normal_w: T.Optional[torch.Tensor] = None,  # (b, n, 3)
        albedo: T.Optional[torch.Tensor] = None,  # (b, n, 3) [0, 1]
        roughness_metallic: T.Optional[torch.Tensor] = None,  # (b, n, 2)  [0, 1]
        ray_origin_direction_w: T.Optional[torch.Tensor] = None,  # (b, n, 6_origin_w_dir_w)
        alpha: T.Optional[torch.Tensor] = None,  # (b, n, 1)  [0, 1]
        num_points: int = None,
    ) -> T.Dict[str, torch.Tensor]:
        """
        Compute tokenizer latent given the points. Returns unnormalized latents.

        Args:
            xyz_w:
                (b, n, 3) the point xyz in the n-coordinate
            rgb:
                (b, n, 3) the point rgb [0, 1]
            normal_w:
                (b, n, 3) the point normal in the n-coordinate
            albedo:
                (b, n, 3) [0, 1]
            roughness_metallic:
                (b, n, 2) [0, 1]
            alpha:
                (b, n, 1) [0, 1]

            num_points:
                int, number of points to use to compute the latent

        Returns:
            latent:
                (b, nl, dl), not normalized yet
        """

        # selecting random points for encoder, flow
        batch_size, m, d = xyz_w.shape
        device = xyz_w.device

        if num_points is None:
            num_points = self.pretrained_tokenizer.max_num_encoder_points

        # randomly select encoder and decoder points
        ridxs_encoder = utils.get_subsample_idx(
            n=m,
            num_samples=num_points,
            repeat_if_not_enough=True,
            device=device,
        )  # (num_points,)

        # compute latent
        out_dict = self.pretrained_tokenizer.get_latents(
            xyz_w=xyz_w[:, ridxs_encoder] if xyz_w is not None else None,
            rgb=rgb[:, ridxs_encoder] if rgb is not None else None,
            normal_w=normal_w[:, ridxs_encoder] if normal_w is not None and normal_w.ndim > 1 else None,
            ray_origin_direction_w=ray_origin_direction_w[:, ridxs_encoder]
            if ray_origin_direction_w is not None and ray_origin_direction_w.ndim > 1
            else None,
            albedo=albedo[:, ridxs_encoder] if albedo is not None and albedo.ndim > 1 else None,
            roughness_metallic=roughness_metallic[:, ridxs_encoder]
            if roughness_metallic is not None and roughness_metallic.ndim > 1
            else None,
            alpha=alpha[:, ridxs_encoder] if alpha is not None and alpha.ndim > 1 else None,
            num_latent=self.num_latent,
        )
        latents = out_dict["latent_tokens"]  # (b, num_latent, d)
        assert latents.size(-2) == self.num_latent
        latents_mean = latents

        if self.debug:
            assert latents.isfinite().all(), f"nan: {latents.isnan().any()}, inf: {latents.isinf().any()}"

        # sample shape_latent from q(s|y)
        if self.sample_posterior:
            latents = latents_mean + self.std_posterior * torch.randn_like(latents_mean)  # (b, num_latent, dim_latent)

        latent_coord = out_dict["latent_coord"]  # (b, num_latent, dn)

        return dict(
            latent_coord=latent_coord,  # (b, num_latent, dn)
            latents=latents,  # (b, num_latent, dim_latent)
        )  # (b, nl, dl)

    @staticmethod
    def multiview_cell_tag(k: int, keep_camera: bool) -> str:
        """Metric-name suffix for one grid cell, e.g. ``k4_cam``."""
        return f"k{int(k)}_{'cam' if keep_camera else 'nocam'}"

    def _draw_drop_camera(
        self,
        batch_size: int,
        prob: T.Optional[float] = None,
    ) -> T.Optional[torch.Tensor]:
        """Draw the per-sample camera-dropout mask.

        Args:
            batch_size:
                int, b.
            prob:
                float, drop probability. None -> `optim_config["prob_drop_cond_camera"]`.

        Returns:
            (b,) bool, True where camera conditioning is zeroed. None when the encoder
            consumes no cameras, in which case there is nothing to drop.
        """
        if not self.patch_encoder.uses_camera:
            return None
        if prob is None:
            prob = self.optim_config.get("prob_drop_cond_camera", 0.0)
        return torch.rand(batch_size, device=self.device) < prob  # (b,) bool

    def _sample_k(self, global_step: int) -> int:
        """Sample k (number of conditioning views) deterministically from global_step.

        Seeds a fresh CPU Generator with `global_step`, so every DDP rank agrees on k without a
        broadcast and the global RNG stream is untouched (perturbing it would desynchronize
        data augmentation across ranks). `global_step` advances per OPTIMIZER step, so with
        accumulate_grad_batches > 1 a whole accumulation window shares one k.

        Args:
            global_step:
                int, Lightning's optimizer-step counter.

        Returns:
            int, k in [1, len(self.train_view_count_weights)].
        """
        gen = torch.Generator(device="cpu")
        gen.manual_seed(int(global_step))
        idx = torch.multinomial(
            self.train_view_count_weights,  # (num_k,)
            num_samples=1,
            generator=gen,
        ).item()
        return int(idx) + 1

    def get_image_conditioning(
        self,
        straight_rgb: torch.Tensor,  # (b, q, h, w, 3rgb) [0, 1]
        alpha: torch.Tensor,  # (b, q, h, w, 1) [0, 1]
        H_c2w: torch.Tensor = None,  # (b, q, 4, 4)
        intrinsic: torch.Tensor = None,  # (b, q, 3, 3)
        drop_camera: torch.Tensor = None,  # (b,) bool
        use_ema: bool = False,
    ):
        """
        Compute image conditioning tokens.

        Args:
            straight_rgb:
                (b, q, h, w, 3rgb) [0, 1], before multiplied with alpha to remove background
            alpha:
                (b, q, h, w, 1) [0, 1], alpha map that can be multiplied to remove background
            H_c2w:
                (b, q, 4, 4)  camera pose
            intrinsic:
                (b, q, 3, 3) camera intrinsic at the resolution of straight_rgb
            drop_camera:
                (b,) bool, True for samples whose camera-derived conditioning should be
                zeroed out.  Dropping is per SAMPLE, not per view: all q views of a
                sample share the decision, so the model never sees one object with the
                camera known for some views and unknown for others.  None drops nothing.
            use_ema:
                read the EMA copy of `view_idx_embed` instead of the live weights. Pass True
                wherever the DiT is also read from EMA (sampling / validation) so both sides
                of the cond pipeline come from the same averaged snapshot. Inert when
                `use_view_idx_embed` is False.

        Returns:
            cond_tokens:
                (b, q * num_token_per_view, dim_cond_token)
        """

        b, q, h, w, _3rgb = straight_rgb.shape

        if self.patch_encoder.uses_camera:
            assert H_c2w is not None and intrinsic is not None

        if drop_camera is not None:
            assert drop_camera.shape == (b,), f"{drop_camera.shape} != {(b,)}"
            # (b, 1) so the encoder broadcasts one decision across the sample's q views.
            drop_camera = drop_camera.reshape(b, 1)  # (b, 1)

        if self.cond_use_pixel_plucker:
            # ro, rd = utils.generate_camera_rays(
            #     cam_poses=H_c2w.reshape(b * q, 4, 4),  # (bq, 4, 4)
            #     intrinsics=intrinsic.reshape(b * q, 3, 3),  # (bq, 3, 3)
            #     width_px=w,
            #     height_px=h,
            #     use_quick_inv_intrinsic=True,
            #     normalize_ray_direction=True,
            # )  # (bq, h, w, 3)
            # pixel_plucker = utils.get_plucker_representation(
            #     ray_origin=ro.reshape(b, q, h, w, 3),
            #     ray_direction=rd.reshape(b, q, h, w, 3),
            # )  # (b, q, h, w, 6)
            # # The encoder's conv branch is channel-first, like every other input_type.
            # pixel_plucker = pixel_plucker.permute(0, 1, 4, 2, 3)  # (b, q, 6, h, w)

            # we choose to not provide pixel plucker here and inside
            # spatial dino, so the resizing is reflected in the pixel plucker
            pixel_plucker = None
        else:
            pixel_plucker = None

        # no need to wrap with torch.no_grad(). we handle it inside
        # with torch.autocast(device_type=straight_rgb.device.type, dtype=torch.bfloat16, enabled=True):
        # assert not self.patch_encoder.dinov2_model.training
        # for name, param in self.patch_encoder.dinov2_model.named_parameters():
        #     assert not param.requires_grad, f"{name} requires grad"

        out_dict = self.patch_encoder(
            premultiplied_rgb=(straight_rgb * alpha).permute(0, 1, 4, 2, 3),  # (b, q, 3rgb, h, w) [0, 1]
            xyz_w=None,
            plucker=pixel_plucker,  # (b, q, 6, h, w) or None
            alpha=alpha.permute(0, 1, 4, 2, 3),  # (b, q, 1, h, w)  [0, 1]
            H_c2w=H_c2w,  # (b, q, 4, 4)
            intrinsic=intrinsic,  # (b, q, 3, 3)
            drop_camera=drop_camera,  # (b, 1) or None
            use_grad_checkpointing=self.optim_config["patch_encoder_use_grad_checkpointing"],
        )
        cond_feature = out_dict["out_tokens"]  # (b, q, num_extra + phpw, d)

        if self.view_idx_embed is not None:
            # Bias every token of view i by row i. Added after the encoder and before the
            # DiT, which gives CFG semantics for free: ConditionEmbedder.token_drop replaces
            # the whole token, so a CFG-dropped sample loses the view bias with it.
            assert q <= self.view_idx_embed.num_embeddings, (
                f"q={q} exceeds view_idx_embed table size {self.view_idx_embed.num_embeddings}"
            )
            embed_module = self.view_idx_embed_ema.module if use_ema else self.view_idx_embed
            view_idx = torch.arange(q, device=cond_feature.device)  # (q,)
            view_emb = embed_module(view_idx)  # (q, d)
            cond_feature = cond_feature + view_emb.view(1, q, 1, -1)  # (b, q, num_extra + phpw, d)

        _b, _q, _ntoken_per_view, d = cond_feature.shape
        cond_feature = cond_feature.reshape(b, q * _ntoken_per_view, d)  # (b, num_tokens, d)

        return cond_feature  # (b, num_tokens, d)

    def _collate_batch(self, batch: T.Dict[str, T.Any]):
        # on the fly rendering the raw mesh to get rgbd images
        if isinstance(batch, dict):
            pass
        elif isinstance(batch, list):
            if batch[0].get("dset_type", None) in [
                "vpg_generator_with_pcd_with_cond",
                "img_cond_ldm",
                "lito_img_cond_ldm",
                "lito_img_cond_ldm_with_rgbd_cond_or_sphere",
            ]:
                batch = default_collate(batch)
            else:
                raise NotImplementedError
        else:
            raise NotImplementedError(batch["dset_type"])
        return batch

    def _step(
        self,
        batch: T.Dict[str, T.Any],
        batch_idx: int,
        split: str,
        num_views: T.Optional[int] = None,
        prob_drop_camera: T.Optional[float] = None,
    ):
        """
        Args:
            batch:
                a dict, containing:

                point_xyz_w:
                    (b, n, 3) the point xyz in the n-coordinate
                point_rgb:
                    (b, n, 3) or -1, the point rgb [0, 1]
                point_normal_w:
                    (b, n, 3) or -1, the point normal in the n-coordinate
                point_albedo:
                    (b, n, 3) or -1, [0, 1]
                point_roughness_metallic:
                    (b, n, 3) or -1, [0, 1]
                point_alpha:
                    (b, n, 1) or -1, [0, 1]

                rgbd_dict_cond:
                    H_c2w:
                        (b, q, 4, 4)
                    intrinsic:
                        (b, q, 3, 3)
                    rgb:
                        (b, q, h, w, 3rgb) [0, 1], straight
                    alpha:
                        (b, q, h, w, 1) [0, 1]

            batch_idx:

            num_views:
                int, use exactly this many conditioning views (the leading k of the
                delivered q). None -> `_sample_k(global_step)` while training, and
                `self.num_cond_views` otherwise. The validation grid passes it explicitly.

            prob_drop_camera:
                float, per-sample probability of zeroing the camera conditioning. None ->
                `optim_config["prob_drop_cond_camera"]`. The validation grid passes 0.0 / 1.0
                to pin a cell. Inert when the encoder consumes no cameras.

        Returns:

        """
        # get tokenizer latent
        ldict = self.get_tokenizer_unnormalized_latent(
            xyz_w=batch["point_xyz_w"],  # (b, n, 3xyz_w)
            rgb=batch["point_rgb"],  # (b, n, 3rgb) [0, 1]
            normal_w=batch.get("point_normal_w", None),
            albedo=batch.get("point_albedo", None),  # (b, n, 3) [0, 1]
            roughness_metallic=batch.get("point_roughness_metallic", None),  # (b, n, 2)  [0, 1]
            ray_origin_direction_w=batch.get("point_ray_origin_direction_w", None),  # (b, n, 6_origin_w_dir_w)
            alpha=batch.get("point_alpha", None),  # (b, n, 1)  [0, 1]
            num_points=self.optim_config["num_tokenizer_points"],
        )  # (b, nl, dl)  unnormalized
        unnormalized_latent = ldict["latents"]  # (b, nl, dl)
        latent_coord = ldict["latent_coord"]  # (b, nl, dc)
        assert self.num_latent == unnormalized_latent.size(1)

        # # normalized_latent = self.normalize_latent(latents=unnormalized_latent)  # (b, nl, dl)
        # # concatenate latent coord at the end
        # if self.include_latent_coord:
        #     assert latent_coord is not None
        #     assert latent_coord.size(1) == self.num_latent
        #     assert latent_coord.size(2) == 3, f"not implemented yet ({latent_coord.shape})"
        #     normalized_latent = torch.cat(
        #         [
        #             normalized_latent,
        #             latent_coord,  # latent coord is not normalized
        #         ],
        #         dim=-1,
        #     )  # (b, nl, dl+dc)

        normalized_latent = self.normalize_latent_v2(
            feature=unnormalized_latent,  # (b, nl, dl)
            xyz=latent_coord,  # (b, nl, dc)
        )  # (b, nl, dl)

        # get image conditioning
        # Resolve k (how many of the delivered cond views this step uses):
        # - explicit `num_views` wins (the validation grid pins it)
        # - training draws it from global_step, so every DDP rank agrees on the tensor shape
        # - otherwise fall back to the configured maximum (the single-view path)
        if num_views is not None:
            k = int(num_views)
        elif split == "train":
            k = self._sample_k(int(self.global_step))
        else:
            k = int(self.num_cond_views)
        assert 1 <= k <= self.num_cond_views, f"k={k} outside [1, num_cond_views={self.num_cond_views}]"
        q_avail = batch["rgbd_dict_cond"]["rgb"].size(1)
        assert k <= q_avail, f"k={k} but the dataloader only delivered {q_avail} cond view(s)"

        # Per-SAMPLE camera dropout, matching how the DiT drops its conditioning tokens
        # (dit.py TokenDropout draws one Bernoulli per batch element). All k views of a sample
        # share the decision (get_image_conditioning broadcasts (b,) -> (b, 1)), so the model
        # never sees a sample with mixed pose availability. p=0 / p=1 are exact, which is how
        # the validation grid pins a cell (rand is in [0, 1)).
        b = normalized_latent.size(0)
        drop_cond_camera = self._draw_drop_camera(batch_size=b, prob=prob_drop_camera)  # (b,) bool or None

        cond_tokens = self.get_image_conditioning(
            straight_rgb=batch["rgbd_dict_cond"]["rgb"][:, :k],  # (b, k, h, w, 3rgb) [0, 1]
            alpha=batch["rgbd_dict_cond"]["alpha"][:, :k],  # (b, k, h, w, 1) [0, 1]
            H_c2w=batch["rgbd_dict_cond"]["H_c2w"][:, :k],  # (b, k, 4, 4)
            intrinsic=batch["rgbd_dict_cond"]["intrinsic"][:, :k],  # (b, k, 3, 3)
            drop_camera=drop_cond_camera,  # (b,) bool or None
            use_ema=False,  # training reads the live embedding; EMA is for eval only
        )  # (b, k * num_token_per_view, d)

        # compute velocity loss
        alpha_mode = None
        if self.mode == "flow_matching":
            out_dict = self.compute_velocity_loss(
                x=normalized_latent,  # (b, nl, dl) normalized  (dl = tokenizer_dl + 3 if include_latent_coord)
                cond_tokens=cond_tokens,  # (b, num_cond_tokens, d)
            )
            loss = out_dict["loss"]  # (,)

        elif self.mode == "imf":
            # out_dict = self.imf_compute_loss_v2(
            out_dict = self.imf_compute_loss(
                x=normalized_latent,  # (b, nl, dl) normalized  (dl = tokenizer_dl + 3 if include_latent_coord)
                cond_tokens=cond_tokens,  # (b, num_cond_tokens, d)
            )
            loss = out_dict["loss"]  # (,)
            loss_u_raw = out_dict["loss_u_raw"]  # (,)
            loss_v_raw = out_dict["loss_v_raw"]  # (,)
            loss_u_fm_raw = out_dict["loss_u_fm_raw"]  # (,)
            loss_u_mf_raw = out_dict["loss_u_mf_raw"]  # (,)
            dudt_avg = out_dict["dudt_avg"]
            dudt_std = out_dict["dudt_std"]
            dudt_max = out_dict["dudt_max"]
            dudt_min = out_dict["dudt_min"]
            dt_dudt_avg = out_dict["dt_dudt_avg"]
            dt_dudt_std = out_dict["dt_dudt_std"]
            dt_dudt_max = out_dict["dt_dudt_max"]
            dt_dudt_min = out_dict["dt_dudt_min"]

            for name, val in [
                ["loss_u_raw", loss_u_raw],
                ["loss_v_raw", loss_v_raw],
                ["loss_u_fm_raw", loss_u_fm_raw],
                ["loss_u_mf_raw", loss_u_mf_raw],
                ["dudt_avg", dudt_avg],
                ["dudt_std", dudt_std],
                ["dudt_max", dudt_max],
                ["dudt_min", dudt_min],
                ["dt_dudt_avg", dt_dudt_avg],
                ["dt_dudt_std", dt_dudt_std],
                ["dt_dudt_max", dt_dudt_max],
                ["dt_dudt_min", dt_dudt_min],
            ]:
                if val is None:
                    continue

                self.log(
                    name=f"{split}/{name}",
                    value=val.item() if isinstance(val, torch.Tensor) else val,
                    on_step=True,
                    on_epoch=True,
                    prog_bar=True,
                    logger=True,
                    batch_size=cond_tokens.shape[0],
                    sync_dist=True,
                )

        elif self.mode == "tvm":
            out_dict = self.tvm_compute_loss(
                x=normalized_latent,  # (b, nl, dl) normalized
                cond_tokens=cond_tokens,  # (b, num_cond_tokens, d)
            )
            loss = out_dict["loss"]  # (,)
            loss_terminal = out_dict["loss_terminal"]  # (,)
            loss_fm = out_dict["loss_fm"]  # (,)
            dudt_avg = out_dict["dudt_avg"]
            dudt_std = out_dict["dudt_std"]
            dudt_max = out_dict["dudt_max"]
            dudt_min = out_dict["dudt_min"]
            dt_dudt_avg = out_dict["dt_dudt_avg"]
            dt_dudt_std = out_dict["dt_dudt_std"]
            dt_dudt_max = out_dict["dt_dudt_max"]
            dt_dudt_min = out_dict["dt_dudt_min"]

            for name, val in [
                ["loss_terminal", loss_terminal],
                ["loss_fm", loss_fm],
                ["dudt_avg", dudt_avg],
                ["dudt_std", dudt_std],
                ["dudt_max", dudt_max],
                ["dudt_min", dudt_min],
                ["dt_dudt_avg", dt_dudt_avg],
                ["dt_dudt_std", dt_dudt_std],
                ["dt_dudt_max", dt_dudt_max],
                ["dt_dudt_min", dt_dudt_min],
            ]:
                if val is None:
                    continue

                self.log(
                    name=f"{split}/{name}",
                    value=val.item() if isinstance(val, torch.Tensor) else val,
                    on_step=True,
                    on_epoch=True,
                    prog_bar=True,
                    logger=True,
                    batch_size=cond_tokens.shape[0],
                    sync_dist=True,
                )

        elif self.mode == "af":
            out_dict = self.af_compute_loss(
                x=normalized_latent,  # (b, nl, dl) normalized  (dl = tokenizer_dl + 3 if include_latent_coord)
                cond_tokens=cond_tokens,  # (b, num_cond_tokens, d)
            )
            alpha = out_dict["alpha"]
            alpha_mode = out_dict["alpha_mode"]
            loss = out_dict["loss"]  # (,)
            loss_u_raw = out_dict["loss_u_raw"]  # (,)
            loss_u_fm_raw = out_dict["loss_u_fm_raw"]  # (,)
            loss_u_mf_raw = out_dict["loss_u_mf_raw"]  # (,)
            dudt_avg = out_dict["dudt_avg"]
            dudt_std = out_dict["dudt_std"]
            dudt_max = out_dict["dudt_max"]
            dudt_min = out_dict["dudt_min"]
            dt_dudt_avg = out_dict["dt_dudt_avg"]
            dt_dudt_std = out_dict["dt_dudt_std"]
            dt_dudt_max = out_dict["dt_dudt_max"]
            dt_dudt_min = out_dict["dt_dudt_min"]

            for name, val in [
                ["alpha", alpha],
                ["loss_u_raw", loss_u_raw],
                ["loss_u_fm_raw", loss_u_fm_raw],
                ["loss_u_mf_raw", loss_u_mf_raw],
                ["dudt_avg", dudt_avg],
                ["dudt_std", dudt_std],
                ["dudt_max", dudt_max],
                ["dudt_min", dudt_min],
                ["dt_dudt_avg", dt_dudt_avg],
                ["dt_dudt_std", dt_dudt_std],
                ["dt_dudt_max", dt_dudt_max],
                ["dt_dudt_min", dt_dudt_min],
            ]:
                if val is None:
                    continue

                self.log(
                    name=f"{split}/{name}",
                    value=val.item() if isinstance(val, torch.Tensor) else val,
                    on_step=True,
                    on_epoch=True,
                    prog_bar=True,
                    logger=True,
                    batch_size=cond_tokens.shape[0],
                    sync_dist=True,
                )

        elif self.mode == "fd":
            num_fd_views = self.optim_config["num_fd_views"]
            if num_fd_views is None or num_fd_views < 0:
                num_fd_views = batch["rgbd_dict_cond"]["rgb"].size(1)

            # resize gt image if needed (cond_token is already computed)
            # this is because when rendering with image_decoder the sd_vae needs
            # the image to be of size of multiple of 8
            render_width_px = self.optim_config.get("fd_img_width_px", -1)
            if render_width_px < 0:
                render_width_px = batch["rgbd_dict_cond"]["rgb"].size(-2)

            _scale = render_width_px / batch["rgbd_dict_cond"]["rgb"].size(-2)
            render_height_px = round(batch["rgbd_dict_cond"]["rgb"].size(-3) * _scale)

            rdict = self._resize_imgs(
                new_width_px=render_width_px,
                new_height_px=render_height_px,
                rgb=batch["rgbd_dict_cond"]["rgb"][:, :num_fd_views],  # (b, q, h, w, 3rgb) [0, 1] straight
                alpha=batch["rgbd_dict_cond"]["alpha"][:, :num_fd_views],  # (b, q, h, w, 1) [0, 1]
                H_c2w=batch["rgbd_dict_cond"]["H_c2w"][:, :num_fd_views],  # (b, q, 4, 4)
                intrinsic=batch["rgbd_dict_cond"]["intrinsic"][:, :num_fd_views],  # (b, q, 3, 3)
            )

            out_dict = self.fd_compute_loss(
                x=normalized_latent,  # (b, nl, dl) normalized  (dl = tokenizer_dl + 3 if include_latent_coord)
                cond_tokens=cond_tokens,  # (b, num_cond_tokens, d)
                rgb=rdict["rgb"],  # (b, q, h, w, 3rgb) [0, 1] straight
                alpha=rdict["alpha"],  # (b, q, h, w, 1) [0, 1]
                H_c2w=rdict["H_c2w"],  # (b, q, 4, 4)
                intrinsic=rdict["intrinsic"],  # (b, q, 3, 3)
                xyz_w=batch["point_xyz_w"]
                if self.optim_config["fd_init_coord_src"] in ["given", "given_xyz"]
                else None,  # (b, n, 3xyz_w)
                # NOT `fd_sampling_steps` -- that one is the tokenizer's occupancy-xyz
                # solver (steps_for_sample_xyz), a different ODE entirely.
                num_steps=self.optim_config.get("fd_rollout_num_steps", 1),
                grad_method=self.optim_config.get("fd_rollout_grad_method", "unrolled"),
            )
            loss = out_dict["loss"]  # (,)
            del out_dict["loss"]

            for name, est_name, gt_name in [
                ["rgb", "gen_rgb", "ref_rgb"],  # (b, q, h, w, 3rgb) [0, 1] premultiplied
                ["alpha", "gen_alpha", "ref_alpha"],  # (b, q, h, w, 3rgb) [0, 1] premultiplied
            ]:
                est = out_dict[est_name]  # (bq, 3rgb, h, w) [0, 1] premultiplied
                gt = out_dict[gt_name]  # (bq, 3rgb, h, w) [0, 1] premultiplied
                del out_dict[est_name]
                del out_dict[gt_name]

                # Visualize samples on rank 0
                if self.global_rank == 0 and batch_idx % self.optim_config.get("fd_plot_every_iter", 500) == 0:
                    with torch.no_grad():
                        num_samples_to_plot = 8
                        num_views_to_plot = 4
                        gt = (gt[:num_samples_to_plot, :num_views_to_plot].float().clamp(min=0, max=1) * 255).to(
                            dtype=torch.uint8
                        )  # (b', q', h, w, 3) uint8
                        est = (est[:num_samples_to_plot, :num_views_to_plot].float().clamp(min=0, max=1) * 255).to(
                            dtype=torch.uint8
                        )  # (b', q', h, w, 3) uint8

                        try:
                            tensorboard_logger: SummaryWriter = self.loggers[0].experiment
                            _b, _q, _h, _w, _d = gt.shape
                            img_vis = torch.cat(
                                [
                                    est.reshape(_b * _q, _h, _w, _d),
                                    gt.reshape(_b * _q, _h, _w, _d),
                                ],
                                dim=-2,
                            )  # (b'*q', h, w*2, d), uint8
                            tensorboard_logger.add_images(
                                tag=f"{split}/{name}_est_gt",
                                img_tensor=img_vis,
                                dataformats="NHWC",
                                global_step=self.trainer.global_step,
                            )
                        except Exception:
                            pass

                del est
                del gt

            for name, val in out_dict.items():
                if val is None:
                    continue

                self.log(
                    name=f"{split}/{name}",
                    value=val.item() if isinstance(val, torch.Tensor) else val,
                    on_step=True,
                    on_epoch=True,
                    prog_bar=True,
                    logger=True,
                    batch_size=cond_tokens.shape[0],
                    sync_dist=True,
                )

        elif self.mode == "af+fd":
            # alpha flow
            out_dict = self.af_compute_loss(
                x=normalized_latent,  # (b, nl, dl) normalized  (dl = tokenizer_dl + 3 if include_latent_coord)
                cond_tokens=cond_tokens,  # (b, num_cond_tokens, d)
            )
            alpha = out_dict["alpha"]
            alpha_mode = out_dict["alpha_mode"]
            loss_af = out_dict["loss"]  # (,)

            loss_u_raw = out_dict["loss_u_raw"]  # (,)
            loss_u_fm_raw = out_dict["loss_u_fm_raw"]  # (,)
            loss_u_mf_raw = out_dict["loss_u_mf_raw"]  # (,)
            dudt_avg = out_dict["dudt_avg"]
            dudt_std = out_dict["dudt_std"]
            dudt_max = out_dict["dudt_max"]
            dudt_min = out_dict["dudt_min"]
            dt_dudt_avg = out_dict["dt_dudt_avg"]
            dt_dudt_std = out_dict["dt_dudt_std"]
            dt_dudt_max = out_dict["dt_dudt_max"]
            dt_dudt_min = out_dict["dt_dudt_min"]

            for name, val in [
                ["alpha", alpha],
                ["loss_af", loss_af],
                ["loss_u_raw", loss_u_raw],
                ["loss_u_fm_raw", loss_u_fm_raw],
                ["loss_u_mf_raw", loss_u_mf_raw],
                ["dudt_avg", dudt_avg],
                ["dudt_std", dudt_std],
                ["dudt_max", dudt_max],
                ["dudt_min", dudt_min],
                ["dt_dudt_avg", dt_dudt_avg],
                ["dt_dudt_std", dt_dudt_std],
                ["dt_dudt_max", dt_dudt_max],
                ["dt_dudt_min", dt_dudt_min],
            ]:
                if val is None:
                    continue

                self.log(
                    name=f"{split}/{name}",
                    value=val.item() if isinstance(val, torch.Tensor) else val,
                    on_step=True,
                    on_epoch=True,
                    prog_bar=True,
                    logger=True,
                    batch_size=cond_tokens.shape[0],
                    sync_dist=True,
                )

            ## fd loss
            num_fd_views = self.optim_config["num_fd_views"]
            if num_fd_views is None or num_fd_views < 0:
                num_fd_views = batch["rgbd_dict_cond"]["rgb"].size(1)

            # resize gt image if needed (cond_token is already computed)
            # this is because many feature encoder expect resolution = multiple of 8
            render_width_px = self.optim_config.get("fd_img_width_px", -1)
            if render_width_px < 0:
                render_width_px = batch["rgbd_dict_cond"]["rgb"].size(-2)

            _scale = render_width_px / batch["rgbd_dict_cond"]["rgb"].size(-2)
            render_height_px = round(batch["rgbd_dict_cond"]["rgb"].size(-3) * _scale)

            rdict = self._resize_imgs(
                new_width_px=render_width_px,
                new_height_px=render_height_px,
                rgb=batch["rgbd_dict_cond"]["rgb"][:, :num_fd_views],  # (b, q, h, w, 3rgb) [0, 1] straight
                alpha=batch["rgbd_dict_cond"]["alpha"][:, :num_fd_views],  # (b, q, h, w, 1) [0, 1]
                H_c2w=batch["rgbd_dict_cond"]["H_c2w"][:, :num_fd_views],  # (b, q, 4, 4)
                intrinsic=batch["rgbd_dict_cond"]["intrinsic"][:, :num_fd_views],  # (b, q, 3, 3)
            )

            out_dict = self.fd_compute_loss(
                x=normalized_latent,  # (b, nl, dl) normalized  (dl = tokenizer_dl + 3 if include_latent_coord)
                cond_tokens=cond_tokens,  # (b, num_cond_tokens, d)
                rgb=rdict["rgb"],  # (b, q, h, w, 3rgb) [0, 1] straight
                alpha=rdict["alpha"],  # (b, q, h, w, 1) [0, 1]
                H_c2w=rdict["H_c2w"],  # (b, q, 4, 4)
                intrinsic=rdict["intrinsic"],  # (b, q, 3, 3)
                xyz_w=batch["point_xyz_w"]
                if self.optim_config["fd_init_coord_src"] in ["given", "given_xyz"]
                else None,  # (b, n, 3xyz_w)
                # NOT `fd_sampling_steps` -- that one is the tokenizer's occupancy-xyz
                # solver (steps_for_sample_xyz), a different ODE entirely.
                num_steps=self.optim_config.get("fd_rollout_num_steps", 1),
                grad_method=self.optim_config.get("fd_rollout_grad_method", "unrolled"),
            )
            loss_fd = out_dict["loss"]  # (,)
            del out_dict["loss"]

            for name, est_name, gt_name in [
                ["rgb", "gen_rgb", "ref_rgb"],  # (b, q, h, w, 3rgb) [0, 1] premultiplied
                ["alpha", "gen_alpha", "ref_alpha"],  # (b, q, h, w, 3rgb) [0, 1] premultiplied
            ]:
                est = out_dict[est_name]  # (bq, 3rgb, h, w) [0, 1] premultiplied
                gt = out_dict[gt_name]  # (bq, 3rgb, h, w) [0, 1] premultiplied
                del out_dict[est_name]
                del out_dict[gt_name]

                # Visualize samples on rank 0
                if self.global_rank == 0 and batch_idx % self.optim_config.get("fd_plot_every_iter", 500) == 0:
                    with torch.no_grad():
                        num_samples_to_plot = 8
                        num_views_to_plot = 4
                        gt = (gt[:num_samples_to_plot, :num_views_to_plot].float().clamp(min=0, max=1) * 255).to(
                            dtype=torch.uint8
                        )  # (b', q', h, w, 3) uint8
                        est = (est[:num_samples_to_plot, :num_views_to_plot].float().clamp(min=0, max=1) * 255).to(
                            dtype=torch.uint8
                        )  # (b', q', h, w, 3) uint8

                        try:
                            tensorboard_logger: SummaryWriter = self.loggers[0].experiment
                            _b, _q, _h, _w, _d = gt.shape
                            img_vis = torch.cat(
                                [
                                    est.reshape(_b * _q, _h, _w, _d),
                                    gt.reshape(_b * _q, _h, _w, _d),
                                ],
                                dim=-2,
                            )  # (b'*q', h, w*2, d), uint8
                            tensorboard_logger.add_images(
                                tag=f"{split}/{name}_est_gt",
                                img_tensor=img_vis,
                                dataformats="NHWC",
                                global_step=self.trainer.global_step,
                            )
                        except Exception:
                            pass

                del est
                del gt

            for name, val in out_dict.items():
                if val is None:
                    continue

                self.log(
                    name=f"{split}/{name}",
                    value=val.item() if isinstance(val, torch.Tensor) else val,
                    on_step=True,
                    on_epoch=True,
                    prog_bar=True,
                    logger=True,
                    batch_size=cond_tokens.shape[0],
                    sync_dist=True,
                )

            self.log(
                name=f"{split}/loss_fd",
                value=loss_fd.item() if isinstance(loss_fd, torch.Tensor) else loss_fd,
                on_step=True,
                on_epoch=True,
                prog_bar=True,
                logger=True,
                batch_size=cond_tokens.shape[0],
                sync_dist=True,
            )

            loss = (
                self.optim_config["loss_weight_af_part"] * loss_af + self.optim_config["loss_weight_fd_part"] * loss_fd
            )

        elif self.mode == "e2e":
            oc = self.optim_config

            # draw ODE steps (min == max -> fixed) and cfg scale (min == max -> fixed),
            # both via self.generator_shared so every DDP rank uses the same value (no straggler).
            smin = int(oc["e2e_num_steps_min"])
            smax = int(oc["e2e_num_steps_max"])

            num_steps = int(
                torch.randint(
                    smin,
                    smax + 1,
                    (1,),
                    generator=self.generator_shared,
                    device=self.device,
                ).item()
            )

            cmin = float(oc["e2e_cfg_scale_min"])
            cmax = float(oc["e2e_cfg_scale_max"])

            cfg_scale = float(
                (cmin + (cmax - cmin) * torch.rand((1,), generator=self.generator_shared, device=self.device)).item()
            )

            num_fd_views = oc["num_fd_views"]
            if num_fd_views is None or num_fd_views < 0:
                num_fd_views = batch["rgbd_dict_cond"]["rgb"].size(1)

            # resize gt image if needed (cond_token is already computed)
            render_width_px = oc.get("fd_img_width_px", -1)
            if render_width_px < 0:
                render_width_px = batch["rgbd_dict_cond"]["rgb"].size(-2)
            _scale = render_width_px / batch["rgbd_dict_cond"]["rgb"].size(-2)
            render_height_px = round(batch["rgbd_dict_cond"]["rgb"].size(-3) * _scale)

            rdict = self._resize_imgs(
                new_width_px=render_width_px,
                new_height_px=render_height_px,
                rgb=batch["rgbd_dict_cond"]["rgb"][:, :num_fd_views],  # (b, q, h, w, 3rgb) [0, 1] straight
                alpha=batch["rgbd_dict_cond"]["alpha"][:, :num_fd_views],  # (b, q, h, w, 1) [0, 1]
                H_c2w=batch["rgbd_dict_cond"]["H_c2w"][:, :num_fd_views],  # (b, q, 4, 4)
                intrinsic=batch["rgbd_dict_cond"]["intrinsic"][:, :num_fd_views],  # (b, q, 3, 3)
            )

            out_dict = self.e2e_compute_loss(
                cond_tokens=cond_tokens,  # (b, num_cond_tokens, d)
                rgb=rdict["rgb"],  # (b, q, h, w, 3rgb) [0, 1] straight
                alpha=rdict["alpha"],  # (b, q, h, w, 1) [0, 1]
                H_c2w=rdict["H_c2w"],  # (b, q, 4, 4)
                intrinsic=rdict["intrinsic"],  # (b, q, 3, 3)
                xyz_w=batch["point_xyz_w"] if oc["fd_init_coord_src"] in ["given", "given_xyz"] else None,
                num_steps=num_steps,
                cfg_scale=cfg_scale,
                grad_method=oc["e2e_grad_method"],
                ode_method=oc.get("e2e_ode_method", "euler"),
                ffn_use_grad_checkpointing=oc.get("e2e_ffn_use_grad_checkpointing", False),
            )
            loss_e2e = out_dict["loss"]  # (,)
            del out_dict["loss"]

            for name, est_name, gt_name in [
                ["rgb", "gen_rgb", "ref_rgb"],  # (b, q, h, w, 3rgb) [0, 1] premultiplied
                ["alpha", "gen_alpha", "ref_alpha"],  # (b, q, h, w, 3rgb) [0, 1] premultiplied
            ]:
                est = out_dict[est_name]  # (b, q, h, w, 3) [0, 1] premultiplied
                gt = out_dict[gt_name]  # (b, q, h, w, 3) [0, 1] premultiplied
                del out_dict[est_name]
                del out_dict[gt_name]

                # Visualize samples on rank 0
                if self.global_rank == 0 and batch_idx % oc.get("fd_plot_every_iter", 500) == 0:
                    with torch.no_grad():
                        num_samples_to_plot = 8
                        num_views_to_plot = 4
                        gt = (gt[:num_samples_to_plot, :num_views_to_plot].float().clamp(min=0, max=1) * 255).to(
                            dtype=torch.uint8
                        )  # (b', q', h, w, 3) uint8
                        est = (est[:num_samples_to_plot, :num_views_to_plot].float().clamp(min=0, max=1) * 255).to(
                            dtype=torch.uint8
                        )  # (b', q', h, w, 3) uint8

                        try:
                            tensorboard_logger: SummaryWriter = self.loggers[0].experiment
                            _b, _q, _h, _w, _d = gt.shape
                            img_vis = torch.cat(
                                [
                                    est.reshape(_b * _q, _h, _w, _d),
                                    gt.reshape(_b * _q, _h, _w, _d),
                                ],
                                dim=-2,
                            )  # (b'*q', h, w*2, d), uint8
                            tensorboard_logger.add_images(
                                tag=f"{split}/{name}_est_gt",
                                img_tensor=img_vis,
                                dataformats="NHWC",
                                global_step=self.trainer.global_step,
                            )
                        except Exception:
                            pass

                del est
                del gt

            for name, val in out_dict.items():
                if val is None:
                    continue

                self.log(
                    name=f"{split}/{name}",
                    value=val.item() if isinstance(val, torch.Tensor) else val,
                    on_step=True,
                    on_epoch=True,
                    prog_bar=True,
                    logger=True,
                    batch_size=cond_tokens.shape[0],
                    sync_dist=True,
                )

            loss = loss_e2e

            # optional standard flow-matching regularizer (a separate forward at random t;
            # keeps the velocity field valid at all t, which the ODE rollout alone does not cover)
            if oc.get("loss_weight_e2e_fm", 0) > 1e-8:
                fm_dict = self.compute_velocity_loss(
                    x=normalized_latent,  # (b, nl, dl) normalized
                    cond_tokens=cond_tokens,  # (b, num_cond_tokens, d)
                    ffn_use_grad_checkpointing=oc.get("e2e_ffn_use_grad_checkpointing", False),
                )
                loss_fm = fm_dict["loss"]  # (,)
                loss = loss + oc["loss_weight_e2e_fm"] * loss_fm
                self.log(
                    name=f"{split}/loss_e2e_fm",
                    value=loss_fm.item(),
                    on_step=True,
                    on_epoch=True,
                    prog_bar=True,
                    logger=True,
                    batch_size=cond_tokens.shape[0],
                    sync_dist=True,
                )

            self.log(
                name=f"{split}/loss_e2e",
                value=loss_e2e.item() if isinstance(loss_e2e, torch.Tensor) else loss_e2e,
                on_step=True,
                on_epoch=True,
                prog_bar=True,
                logger=True,
                batch_size=cond_tokens.shape[0],
                sync_dist=True,
            )

        else:
            raise NotImplementedError

        if self.debug:
            assert loss.isfinite().all(), f"nan: {loss.isnan().any()}, inf: {loss.isinf().any()}"

        return dict(
            loss=loss,  # (,)
            # unnormalized_latent=unnormalized_latent,  # (b, nl, dl)  unnormalized
            cond_tokens=cond_tokens,  # (b, num_cond_tokens, d)
            alpha_mode=alpha_mode,
            drop_cond_camera=drop_cond_camera,  # (b,) bool or None
            num_views=k,  # int, how many cond views this step actually used
        )

    def training_step(
        self,
        batch: T.Dict[str, T.Any],
        batch_idx: int,
    ):
        # run collate function
        batch = self._collate_batch(batch)

        out_dict = self._step(
            batch=batch,
            batch_idx=batch_idx,
            split="train",
        )
        loss = out_dict["loss"]  # (,)

        self.log(
            name=self.optim_config["monitor_loss_name"],
            value=loss.item(),
            on_step=True,
            on_epoch=True,
            prog_bar=True,
            logger=True,
            batch_size=out_dict["cond_tokens"].shape[0],
            sync_dist=True,
        )

        # Realized k / camera-drop rate, so the actual sampled distribution is visible in
        # WandB rather than inferred from the config. Only what actually varies.
        extra = {}
        if len(self.train_view_count_weights) > 1:
            extra["train/num_cond_views"] = float(out_dict["num_views"])
        if out_dict["drop_cond_camera"] is not None:
            extra["train/drop_cond_camera_rate"] = out_dict["drop_cond_camera"].float().mean()
        if extra:
            self.log_dict(
                extra,
                on_step=False,
                on_epoch=True,
                prog_bar=False,
                logger=True,
                batch_size=out_dict["cond_tokens"].shape[0],
                sync_dist=True,
            )
        return loss

    def _estimate_gaussians_from_latent(
        self,
        unnormalized_latent: torch.Tensor,  # (b, nl, dl)
        init_coord_src: T.Optional[str] = None,
        latent_coord: T.Optional[torch.Tensor] = None,  # (b, nl, 3)
    ) -> T.List[T.Dict[str, T.Any]]:
        """
        Decode unnormalized latents into 3d gaussians via the pretrained tokenizer.

        This is the decode half of `_render_from_latents`, split out: that method fuses
        decode + render and returns rgb only, so callers that need the renderer's own
        alpha map -- or that render one latent to several camera sets -- would otherwise
        redo the (heavy) ST decode per render.

        Args:
            unnormalized_latent:
                (b, nl, dl), latent tokens in the original scale (already unnormalized).
            init_coord_src:
                how to seed the per-gaussian init coords. If None, falls back to
                `optim_config["st_init_coord_src"]` (typically "sample_xyz"); pass
                "voxel_decoder" to skip the much heavier sample-xyz path.
            latent_coord:
                (b, nl, 3) or None, per-token coords when the latent carries xyz
                (`unnormalize_latents_v2`'s "xyz"). None for feature-only latents.

        Returns:
            list of (b,), each a tokenizer-specific gs_dict of per-sample gaussians.
        """
        if init_coord_src is None:
            init_coord_src = self.optim_config["st_init_coord_src"]

        return self.pretrained_tokenizer.inference_estimate_gaussians(
            fpoint_latent=unnormalized_latent.float(),  # (b, nl, dl)
            init_coord_src=init_coord_src,
            init_coord=None,
            latent_coord=latent_coord,  # (b, nl, 3) or None
            num_points_for_sample_xyz=self.optim_config["st_num_sample_points_for_occ"],
            method_for_sample_xyz=self.optim_config["st_sampling_method"],
            steps_for_sample_xyz=self.optim_config["st_sampling_steps"],
        )

    @torch.no_grad()
    def _render_from_latents(
        self,
        # unnormalized_latent: torch.Tensor,  # (b, nl, dl)
        unnormalized_latent_dict: T.Dict[str, torch.Tensor],  # (b, nl, dl)
        batch: T.Dict[str, T.Any],
    ) -> torch.Tensor:
        """Estimate gaussians from latents and render to RGB images.

        Args:
            unnormalized_latent: Latent tokens in original scale (already unnormalized). (b, nl, dl)
            unnormalized_latent_dict:
                feature: (b, nl, dl)
                xyz: (b, nl, dl)
            batch: The data batch containing camera parameters for rendering.

        Returns:
            Rendered premultiplied RGB images. (b, q, h, w, 3)
        """

        unnormalized_latent = unnormalized_latent_dict["feature"]  # (b, nl, dl)
        latent_coord = unnormalized_latent_dict.get("xyz", None)  # (b, nl, 3)

        if self.mode not in ["fd", "af+fd"] or self.optim_config.get("fd_render_method", "gaussian") == "gaussian":
            gs_dicts = self.pretrained_tokenizer.inference_estimate_gaussians(
                fpoint_latent=unnormalized_latent.float(),  # (b, nl, dl)
                init_coord_src=self.optim_config["st_init_coord_src"],  # "sample_xyz"
                init_coord=None,
                latent_coord=latent_coord,
                num_points_for_sample_xyz=self.optim_config["st_num_sample_points_for_occ"],
                method_for_sample_xyz=self.optim_config["st_sampling_method"],
                steps_for_sample_xyz=self.optim_config["st_sampling_steps"],
            )

            rgbd_dict_cond = batch["rgbd_dict_cond"]
            render_dict = self.pretrained_tokenizer.render_gaussians(
                gs_dicts=gs_dicts,
                H_c2w=rgbd_dict_cond["H_c2w"],  # (b, q, 4, 4)
                intrinsic=rgbd_dict_cond["intrinsic"],  # (b, q, 3, 3)
                width_px=rgbd_dict_cond["rgb"].size(-2),
                height_px=rgbd_dict_cond["rgb"].size(-3),
            )
            est_premultiplied_rgb = render_dict["premultiplied_rgb"]  # (b, q, h, w, 3) [0, 1]

        elif self.mode in ["fd", "af+fd"] and self.optim_config.get("fd_render_method", "gaussian") == "image":
            assert self.pretrained_tokenizer.image_decoder is not None
            # print(f"({self.global_rank}) rendering with image decoder", flush=True)
            rgbd_dict_cond = batch["rgbd_dict_cond"]
            render_dict = self.pretrained_tokenizer.estimate_image(
                fpoint_latent=unnormalized_latent,  # (b, nl, dl)
                H_c2w=rgbd_dict_cond["H_c2w"],  # (b, q, 4, 4)
                intrinsic=rgbd_dict_cond["intrinsic"],  # (b, q, 3, 3)
                width_px=rgbd_dict_cond["rgb"].size(-2),
                height_px=rgbd_dict_cond["rgb"].size(-3),
                return_image=True,
                latent_coord=latent_coord,
            )
            est_premultiplied_rgb = render_dict["rgb_map"]  # (b, q, h, w, 3rgb) [0, 1] black bg
            est_alpha = render_dict["alpha_map"][..., 0:1]  # (b, q, h, w, 1) [0, 1]

        else:
            raise NotImplementedError(self.mode)

        return est_premultiplied_rgb  # (b, q, h, w, 3) [0, 1]

    @torch.no_grad()
    def _resize_imgs(
        self,
        new_width_px: int,
        new_height_px: int,
        rgb: torch.Tensor,  # (b, q, h, w, 3rgb) [0, 1] straight
        alpha: torch.Tensor,  # (b, q, h, w, 1) [0, 1]
        H_c2w: torch.Tensor,  # (b, q, 4, 4)
        intrinsic: torch.Tensor,  # (b, q, 3, 3)
        normal_w: torch.Tensor = None,
    ):
        """
        Resize the images
        """
        h, w = rgb.size(-3), rgb.size(-2)
        rgbd = structures.RGBDImage(
            rgb=rgb,  # (b, q, h, w, 3rgb) [0, 1] straight
            depth=None,
            camera=structures.Camera(
                H_c2w=H_c2w,  # (b, q, 4, 4)
                intrinsic=intrinsic,  # (b, q, 3, 3)
                width_px=w,
                height_px=h,
            ),
            normal_w=normal_w,
            hit_map=None,
            feature=None,
            other_maps={"alpha": alpha},  # (b, q, h, w, 1) [0, 1]
        )

        # resize
        if w != new_width_px or h != new_height_px:
            rgbd = rgbd.resize(
                new_width_px=new_width_px,
                new_height_px=new_height_px,
                interpolation_mode="bilinear",
            )

        return dict(
            rgb=rgbd.rgb,  # (b, q, h, w, 3rgb) [0, 1] striaght
            alpha=rgbd.other_maps["alpha"],  # (b, q, h, w, 1) [0, 1]
            H_c2w=rgbd.camera.H_c2w,
            intrinsic=rgbd.camera.intrinsic,
        )

    @torch.no_grad()
    def _sample_and_gather_for_eval(
        self,
        x0: torch.Tensor,  # (b, nl, dl)
        batch: T.Dict[str, T.Any],
        cond_tokens: torch.Tensor,  # (b, num_cond_tokens, d)
        alpha_mode: T.Optional[str],
    ) -> T.Dict[str, T.Optional[torch.Tensor]]:
        """Sample latents, render to RGB, and gather across DDP ranks.

        One grid cell of the multi-view validation sweep. Mirrors the per-mode sampling in
        the single-view `validation_step` path so the two report comparable numbers; keep
        them in sync when a mode is added there.

        Args:
            x0:
                (b, nl, dl), Starting noise. The caller reuses one draw across every cell so
                differences between cells reflect conditioning, not sampling noise.
            batch:
                Validation batch, already resized if the mode wants that. Supplies the render
                cameras via `_render_from_latents`.
            cond_tokens:
                (b, num_cond_tokens, d), Conditioning for this cell.
            alpha_mode:
                Required in "af" / "af+fd" mode, which branches on it; ignored otherwise.

        Returns:
            dict with keys "fm" and "mf". Each is (b * world_size, q, h, w, 3) uint8 on CPU on
            rank 0, or None on other ranks and for a branch this mode does not produce.
        """

        def _render_and_gather(sampled_x: torch.Tensor) -> T.Optional[torch.Tensor]:
            """(b, nl, dl) normalized latents -> gathered uint8 images on rank 0, None elsewhere."""
            unnormalized_dict = self.unnormalize_latents_v2(normalized_latents=sampled_x)
            est_rgb = self._render_from_latents(
                unnormalized_latent_dict=unnormalized_dict,
                batch=batch,
            )  # (b, q, h, w, 3) [0, 1]
            gathered = self.gather_images_from_all_global_ranks(
                images=est_rgb,
                new_width_px=self.optim_config["fid_width_px"],
                new_height_px=self.optim_config["fid_height_px"],
            )
            return gathered.detach().cpu() if gathered is not None else None

        out: T.Dict[str, T.Optional[torch.Tensor]] = {"fm": None, "mf": None}

        if self.mode in ["flow_matching", "e2e"]:
            sampled_x = self.flow_matching_sampling(
                use_ema=self.eval_ema,
                cfg_scale=self.cfg_scale,
                num_steps=self.optim_config["stg_sampling_steps"],
                x0=x0,  # (b, nl, dl)
                cond_tokens=cond_tokens,  # (b, num_cond_tokens, d)
                method=self.optim_config["stg_sampling_method"],
            )  # (b, nl, dl)
            out["fm"] = _render_and_gather(sampled_x)

        elif self.mode in ["imf", "tvm"]:
            sampled_x_mf = self.imf_sampling(
                x0=x0,  # (b, nl, dl)
                use_ema=self.eval_ema,
                cfg_scale=self.cfg_scale,
                cond_tokens=cond_tokens,  # (b, num_cond_tokens, d)
                num_steps=self.optim_config.get("stg_mf_sampling_steps", 1),
                method=self.optim_config.get("stg_mf_sampling_method", "euler"),
            )  # (b, nl, dl)
            out["mf"] = _render_and_gather(sampled_x_mf)

            sampled_x_fm = self.imf_instantaneous_sampling(
                x0=x0,  # (b, nl, dl)
                use_ema=self.eval_ema,
                cfg_scale=self.cfg_scale,
                cond_tokens=cond_tokens,  # (b, num_cond_tokens, d)
                num_steps=self.optim_config.get("stg_fm_sampling_steps", 100),
                method=self.optim_config.get("stg_fm_sampling_method", "euler"),
            )  # (b, nl, dl)
            out["fm"] = _render_and_gather(sampled_x_fm)

        elif self.mode in ["af", "af+fd"]:
            assert alpha_mode is not None, "af mode requires alpha_mode from the loss _step"
            sampled_x_fm = self.imf_instantaneous_sampling(
                x0=x0,  # (b, nl, dl)
                use_ema=self.eval_ema,
                cfg_scale=self.cfg_scale,
                cond_tokens=cond_tokens,  # (b, num_cond_tokens, d)
                num_steps=self.optim_config.get("stg_fm_sampling_steps", 100),
                method=self.optim_config.get("stg_fm_sampling_method", "euler"),
            )  # (b, nl, dl)
            out["fm"] = _render_and_gather(sampled_x_fm)

            if alpha_mode in ["meanflow", "consistency"]:
                sampled_x_mf = self.imf_sampling(
                    x0=x0,  # (b, nl, dl)
                    use_ema=self.eval_ema,
                    cfg_scale=self.cfg_scale,
                    cond_tokens=cond_tokens,  # (b, num_cond_tokens, d)
                    num_steps=self.optim_config.get("stg_mf_sampling_steps", 1),
                    method=self.optim_config.get("stg_mf_sampling_method", "euler"),
                )  # (b, nl, dl)
                out["mf"] = _render_and_gather(sampled_x_mf)

        elif self.mode == "fd":
            # Single-view path stores fd's 1-step result in the fm slot; match it so the
            # per-cell metric names line up with the single-view ones.
            sampled_x_mf = self.imf_sampling(
                x0=x0,  # (b, nl, dl)
                use_ema=self.eval_ema,
                cfg_scale=self.cfg_scale,
                cond_tokens=cond_tokens,  # (b, num_cond_tokens, d)
                num_steps=1,
                method="euler",
            )  # (b, nl, dl)
            out["fm"] = _render_and_gather(sampled_x_mf)

        else:
            raise NotImplementedError(self.mode)

        return out

    @torch.no_grad()
    def _multiview_validation_step(
        self,
        batch: T.Dict[str, T.Any],
        batch_idx: int,
    ) -> torch.Tensor:
        """Validation over the (k views x camera availability) grid.

        Replaces the single-view sampling path when `valid_view_counts` is set. Two tiers:
        loss for ONE rotated cell on every batch (cheap -- one forward), and the full grid
        sampling sweep plus per-cell FID on the leading `max_sampling_num_batches` batches
        (expensive -- one ODE solve and render per cell).

        `batch_idx` is identical on every rank, so the rotation and the gate are DDP-safe.

        Args:
            batch:
                Validation batch, already collated.
            batch_idx:
                int, index of this validation batch.

        Returns:
            (,), the loss for the rotated cell.
        """
        grid = self.multiview_cells
        k_loss, keep_camera_loss = grid[batch_idx % len(grid)]

        out_dict = self._step(
            batch=batch,
            batch_idx=batch_idx,
            split="valid",
            num_views=k_loss,
            prob_drop_camera=0.0 if keep_camera_loss else 1.0,
        )
        loss = out_dict["loss"]  # (,)
        b = out_dict["cond_tokens"].size(0)

        self.log(
            name=f"valid/{self.optim_config['monitor_loss_name']}",
            value=loss.item() if isinstance(loss, torch.Tensor) else loss,
            on_step=True,
            on_epoch=True,
            prog_bar=True,
            logger=True,
            batch_size=b,
            sync_dist=True,
        )
        self.log(
            name=f"valid/loss_{self.multiview_cell_tag(k=k_loss, keep_camera=keep_camera_loss)}",
            value=loss.item() if isinstance(loss, torch.Tensor) else loss,
            on_step=False,
            on_epoch=True,
            prog_bar=False,
            logger=True,
            batch_size=b,
            sync_dist=True,
            add_dataloader_idx=False,
        )

        max_sampling_batches = self.optim_config.get("max_sampling_num_batches", -1)
        if 0 <= max_sampling_batches <= batch_idx:
            return loss

        # Conditioning comes from the PRE-resize views, matching the single-view path where
        # `_step` runs before the render resize. Safe to alias rather than copy: the resize
        # below REBINDS batch["rgbd_dict_cond"] instead of mutating it.
        cond_src = batch["rgbd_dict_cond"]
        batch["rgbd_dict_cond"] = self._resize_cond_for_render(batch)
        rgbd_dict_cond = batch["rgbd_dict_cond"]

        # GT is rendered from all q cond cameras and shared across cells, so per-cell FID is
        # measured against one fixed reference set. Reuses the single-view buffer -- same
        # content, same resize -- so only the per-cell estimates need their own.
        rgb_gt = rgbd_dict_cond["rgb"] * rgbd_dict_cond["alpha"]  # (b, q, h, w, 3) [0, 1]
        rgb_gt_gathered = self.gather_images_from_all_global_ranks(
            images=rgb_gt,
            new_width_px=self.optim_config["fid_width_px"],
            new_height_px=self.optim_config["fid_height_px"],
        )
        rgb_gt_gathered = rgb_gt_gathered.detach().cpu() if rgb_gt_gathered is not None else None
        if self.global_rank == 0:
            self.validation_rgb_gt.append(rgb_gt_gathered)

        # One noise draw reused by every cell: isolates the effect of conditioning from
        # sampling-noise variance, which otherwise swamps the k-to-k differences.
        x0 = torch.randn(b, self.num_latent, self.dim_latent, device=self.device)  # (b, nl, dl)
        alpha_mode = out_dict.get("alpha_mode", None)

        # Derived from mode + alpha_mode, NOT from whether a gather returned data: gather is
        # None on non-zero ranks, so testing it would set this inconsistently across ranks and
        # break the broadcast-based FID in on_validation_epoch_end.
        if (self.mode in ["imf", "tvm"]) or (
            self.mode in ["af", "af+fd"] and alpha_mode in ["meanflow", "consistency"]
        ):
            self.validation_use_mf = True

        # Encode the widest k ONCE per camera state and slice per cell: SpatialDinov2 flattens
        # (b, q) -> (b*q) with no cross-view op, so a k-view bag is exactly the leading
        # k * num_token_per_view tokens of the max-k bag (the view bias is per-slot, so it
        # survives the slice). Cuts DINOv2 forwards from sum(k) to max_k per camera state.
        max_k = max(k for k, _ in self.multiview_cells)
        cond_max = {}
        for keep_camera in {cam for _, cam in self.multiview_cells}:
            cond_max[keep_camera] = self.get_image_conditioning(
                straight_rgb=cond_src["rgb"][:, :max_k],  # (b, max_k, h, w, 3rgb) [0, 1]
                alpha=cond_src["alpha"][:, :max_k],  # (b, max_k, h, w, 1) [0, 1]
                H_c2w=cond_src["H_c2w"][:, :max_k],  # (b, max_k, 4, 4)
                intrinsic=cond_src["intrinsic"][:, :max_k],  # (b, max_k, 3, 3)
                drop_camera=self._draw_drop_camera(batch_size=b, prob=0.0 if keep_camera else 1.0),
                use_ema=self.eval_ema,
            )  # (b, max_k * num_token_per_view, d)
        num_token_per_view = cond_max[self.multiview_cells[0][1]].size(1) // max_k

        for k, keep_camera in self.multiview_cells:
            sample_dict = self._sample_and_gather_for_eval(
                x0=x0,  # (b, nl, dl)
                batch=batch,
                cond_tokens=cond_max[keep_camera][:, : k * num_token_per_view],  # (b, k * ntok, d)
                alpha_mode=alpha_mode,
            )
            if self.global_rank == 0:
                if sample_dict["fm"] is not None:
                    self.validation_rgb_est_grid[(k, keep_camera)].append(sample_dict["fm"])
                if sample_dict["mf"] is not None:
                    self.validation_rgb_est_mf_grid[(k, keep_camera)].append(sample_dict["mf"])

        return loss

    def _resize_cond_for_render(self, batch: T.Dict[str, T.Any]) -> T.Dict[str, torch.Tensor]:
        """Resize the conditioning views to the render resolution.

        `fd_img_width_px < 0` (the default) means "keep the delivered width"; height follows to
        preserve aspect. Returns a fresh dict, so the caller can keep a reference to the
        pre-resize views for conditioning.

        Args:
            batch:
                validation batch carrying `rgbd_dict_cond`.

        Returns:
            dict of rgb (b, q, h, w, 3rgb), alpha (b, q, h, w, 1), H_c2w (b, q, 4, 4),
            intrinsic (b, q, 3, 3), all at the render resolution.
        """
        rgb = batch["rgbd_dict_cond"]["rgb"]  # (b, q, h, w, 3rgb)
        render_width_px = self.optim_config.get("fd_img_width_px", -1)
        if render_width_px < 0:
            render_width_px = rgb.size(-2)
        render_height_px = round(rgb.size(-3) * (render_width_px / rgb.size(-2)))

        rdict = self._resize_imgs(
            new_width_px=render_width_px,
            new_height_px=render_height_px,
            rgb=rgb,  # (b, q, h, w, 3rgb) [0, 1] straight
            alpha=batch["rgbd_dict_cond"]["alpha"],  # (b, q, h, w, 1) [0, 1]
            H_c2w=batch["rgbd_dict_cond"]["H_c2w"],  # (b, q, 4, 4)
            intrinsic=batch["rgbd_dict_cond"]["intrinsic"],  # (b, q, 3, 3)
        )
        return dict(
            rgb=rdict["rgb"],
            alpha=rdict["alpha"],
            H_c2w=rdict["H_c2w"],
            intrinsic=rdict["intrinsic"],
        )

    @torch.no_grad()
    def validation_step(
        self,
        batch: T.Dict[str, T.Any],
        batch_idx: int,
    ):
        # print(f"({self.global_rank}) validation_step:  self.device: {self.device}")
        # for name, param in self.named_parameters():
        #     if param is not None and isinstance(param, torch.Tensor):
        #         if param.device != self.device:
        #             print(f"({self.global_rank}) name: {name}, device: {param.device}")

        # run collate function
        batch = self._collate_batch(batch)

        # Multi-view mode owns the whole step: it computes the loss over one rotated grid
        # cell and, on the leading batches, sweeps the full grid for sampling + FID. The
        # single-view path below then never runs, so the two never both populate buffers.
        if self.multiview_cells:
            return self._multiview_validation_step(
                batch=batch,
                batch_idx=batch_idx,
            )

        # # resize image if needed
        # if (
        #     self.mode == "fd" and
        #     self.optim_config.get("fd_img_width_px", -1) > 0 and
        #     batch["rgbd_dict_cond"]["rgb"].shape[-2] != self.optim_config.get("fd_img_width_px", -1)
        # ):
        #     rgbd_gt = structures.RGBDImage(
        #         rgb=batch["rgbd_dict_cond"]["rgb"],  # (b, q, h, w, 3rgb) [0, 1] straight
        #         depth=None,
        #         camera=structures.Camera(
        #             H_c2w=batch["rgbd_dict_cond"]["H_c2w"],  # (b, q, 4, 4)
        #             intrinsic=batch["rgbd_dict_cond"]["intrinsic"],  # (b, q, 3, 3)
        #             width_px=batch["rgbd_dict_cond"]["rgb"].size(-2),
        #             height_px=batch["rgbd_dict_cond"]["rgb"].size(-3),
        #         ),
        #         normal_w=None,
        #         hit_map=None,
        #         feature=None,
        #         other_maps={"alpha": batch["rgbd_dict_cond"]["alpha"]},  # (b, q, h, w, 1) [0, 1]
        #     )
        #     xyz_w = batch["point_xyz_w"]  # (b, n, 3xyz_w)  no need to change
        #
        #     # resize gt images
        #     new_w = self.optim_config.get("fd_img_width_px", -1)
        #     _scale = new_w / rgbd_gt.shape[-1]
        #     new_h = round(rgbd_gt.shape[-2] * _scale)
        #     rgbd_gt = rgbd_gt.resize(
        #         new_width_px=new_w,
        #         new_height_px=new_h,
        #         interpolation_mode="bilinear",
        #     )
        #
        #     batch["rgbd_dict_cond"]["rgb"] = rgbd_gt.rgb  # (b, q, h, w, 3rgb) [0, 1] straight
        #     batch["rgbd_dict_cond"]["alpha"] = rgbd_gt.other_maps["alpha"]  # (b, q, h, w, 1) [0, 1]
        #     batch["rgbd_dict_cond"]["H_c2w"] = rgbd_gt.camera.H_c2w  # (b, q, 4, 4)
        #     batch["rgbd_dict_cond"]["intrinsic"] = rgbd_gt.camera.intrinsic  # (b, q, 3, 3)

        out_dict = self._step(
            batch=batch,
            batch_idx=batch_idx,
            split="valid",
        )
        loss = out_dict["loss"]  # (,)
        cond_tokens = out_dict["cond_tokens"]  # (b, num_cond_tokens, d)
        b = cond_tokens.size(0)

        self.log(
            name=f"valid/{self.optim_config['monitor_loss_name']}",
            value=loss.item() if isinstance(loss, torch.Tensor) else loss,
            on_step=True,
            on_epoch=True,
            prog_bar=True,
            logger=True,
            batch_size=b,
            sync_dist=True,
        )

        # --- Sampling and rendering (first batch only to save time) ---
        if self.optim_config.get("max_sampling_num_batches", -1) < 0 or batch_idx < self.optim_config.get(
            "max_sampling_num_batches", -1
        ):
            # resize gt image if needed (cond_token is already computed)
            render_width_px = self.optim_config.get("fd_img_width_px", -1)
            if render_width_px < 0:
                render_width_px = batch["rgbd_dict_cond"]["rgb"].size(-2)

            _scale = render_width_px / batch["rgbd_dict_cond"]["rgb"].size(-2)
            render_height_px = round(batch["rgbd_dict_cond"]["rgb"].size(-3) * _scale)

            rdict = self._resize_imgs(
                new_width_px=render_width_px,
                new_height_px=render_height_px,
                rgb=batch["rgbd_dict_cond"]["rgb"],  # (b, q, h, w, 3rgb) [0, 1] straight
                alpha=batch["rgbd_dict_cond"]["alpha"],  # (b, q, h, w, 1) [0, 1]
                H_c2w=batch["rgbd_dict_cond"]["H_c2w"],  # (b, q, 4, 4)
                intrinsic=batch["rgbd_dict_cond"]["intrinsic"],  # (b, q, 3, 3)
            )
            batch["rgbd_dict_cond"] = dict()  # remove any existing content to be safe
            batch["rgbd_dict_cond"]["rgb"] = rdict["rgb"]
            batch["rgbd_dict_cond"]["alpha"] = rdict["alpha"]
            batch["rgbd_dict_cond"]["H_c2w"] = rdict["H_c2w"]
            batch["rgbd_dict_cond"]["intrinsic"] = rdict["intrinsic"]

            rgbd_dict_cond = batch["rgbd_dict_cond"]
            rgb_gt = rgbd_dict_cond["rgb"] * rgbd_dict_cond["alpha"]  # (b, q, h, w, 3) [0, 1] premultiplied
            rgb_gt_gathered = self.gather_images_from_all_global_ranks(
                images=rgb_gt,
                new_width_px=self.optim_config["fid_width_px"],
                new_height_px=self.optim_config["fid_height_px"],
            )  # (b * world_size, q, h, w, 3) uint8 on rank 0, None elsewhere
            rgb_gt_gathered = rgb_gt_gathered.detach().cpu() if rgb_gt_gathered is not None else None
            if self.global_rank == 0:
                self.validation_rgb_gt.append(rgb_gt_gathered)

            x0 = torch.randn(b, self.num_latent, self.dim_latent, device=self.device)  # (b, nl, dl)

            if self.mode in ["flow_matching", "e2e"]:
                sampled_x = self.flow_matching_sampling(
                    use_ema=self.eval_ema,
                    cfg_scale=self.cfg_scale,
                    num_steps=self.optim_config["stg_sampling_steps"],
                    x0=x0,
                    cond_tokens=cond_tokens,
                    method=self.optim_config["stg_sampling_method"],
                )  # (b, nl, dl)
                # sampled_x = self.unnormalize_latents(sampled_x)
                # est_rgb = self._render_from_latents(sampled_x, batch)

                unnormalized_sampled_dict = self.unnormalize_latents_v2(normalized_latents=sampled_x)
                est_rgb = self._render_from_latents(
                    unnormalized_latent_dict=unnormalized_sampled_dict,
                    batch=batch,
                )

                rgb_est_gathered = self.gather_images_from_all_global_ranks(
                    images=est_rgb,
                    new_width_px=self.optim_config["fid_width_px"],
                    new_height_px=self.optim_config["fid_height_px"],
                )
                rgb_est_gathered = rgb_est_gathered.detach().cpu() if rgb_est_gathered is not None else None
                if self.global_rank == 0:
                    self.validation_rgb_est.append(rgb_est_gathered)

                # plot xyz if xyz is part of the latent
                if unnormalized_sampled_dict.get("xyz", None) is not None:
                    if self.global_rank == 0:
                        num_to_plot = 4
                        tensorboard_logger: SummaryWriter = self.loggers[0].experiment

                        # sampled point cloud
                        tensorboard_logger.add_mesh(
                            tag=f"valid_sampled_x/{batch_idx}",
                            vertices=unnormalized_sampled_dict["xyz"][:num_to_plot].float(),  # (b, nl, 3)
                            colors=None,
                            global_step=self.trainer.global_step,
                        )
                        # reference point cloud
                        tensorboard_logger.add_mesh(
                            tag=f"valid_ref_x/{batch_idx}",
                            vertices=batch["point_xyz_w"][
                                :num_to_plot, : unnormalized_sampled_dict["xyz"].size(1)
                            ].float(),
                            colors=None,
                            global_step=self.trainer.global_step,
                        )

            elif self.mode in ["imf", "tvm"]:
                self.validation_use_mf = True  # all ranks set this consistently

                # Mean flow sampling (1-step distilled) → validation_rgb_est_mf
                sampled_x_mf = self.imf_sampling(
                    x0=x0,
                    use_ema=self.eval_ema,
                    cfg_scale=self.cfg_scale,
                    cond_tokens=cond_tokens,
                    num_steps=self.optim_config.get("stg_mf_sampling_steps", 1),
                    method=self.optim_config.get("stg_mf_sampling_method", "euler"),
                )  # (b, nl, dl)
                # sampled_x_mf = self.unnormalize_latents(sampled_x_mf)
                # est_rgb_mf = self._render_from_latents(sampled_x_mf, batch)

                unnormalized_sampled_dict = self.unnormalize_latents_v2(normalized_latents=sampled_x_mf)
                est_rgb_mf = self._render_from_latents(
                    unnormalized_latent_dict=unnormalized_sampled_dict,
                    batch=batch,
                )

                rgb_est_mf_gathered = self.gather_images_from_all_global_ranks(
                    images=est_rgb_mf,
                    new_width_px=self.optim_config["fid_width_px"],
                    new_height_px=self.optim_config["fid_height_px"],
                )
                rgb_est_mf_gathered = rgb_est_mf_gathered.detach().cpu() if rgb_est_mf_gathered is not None else None
                if self.global_rank == 0:
                    self.validation_rgb_est_mf.append(rgb_est_mf_gathered)

                # plot xyz if xyz is part of the latent
                if unnormalized_sampled_dict.get("xyz", None) is not None:
                    if self.global_rank == 0:
                        num_to_plot = 4
                        tensorboard_logger: SummaryWriter = self.loggers[0].experiment

                        # sampled point cloud
                        tensorboard_logger.add_mesh(
                            tag=f"valid_sampled_x_mf/{batch_idx}",
                            vertices=unnormalized_sampled_dict["xyz"][:num_to_plot].float(),  # (b, nl, 3)
                            colors=None,
                            global_step=self.trainer.global_step,
                        )
                        # reference point cloud
                        tensorboard_logger.add_mesh(
                            tag=f"valid_ref_x/{batch_idx}",
                            vertices=batch["point_xyz_w"][
                                :num_to_plot, : unnormalized_sampled_dict["xyz"].size(1)
                            ].float(),
                            colors=None,
                            global_step=self.trainer.global_step,
                        )

                # Flow matching sampling (instantaneous velocity + ODE) → validation_rgb_est
                sampled_x_fm = self.imf_instantaneous_sampling(
                    x0=x0,
                    use_ema=self.eval_ema,
                    cfg_scale=self.cfg_scale,
                    cond_tokens=cond_tokens,
                    num_steps=self.optim_config.get("stg_fm_sampling_steps", 100),
                    method=self.optim_config.get("stg_fm_sampling_method", "euler"),
                )  # (b, nl, dl)
                # sampled_x_fm = self.unnormalize_latents(sampled_x_fm)
                # est_rgb_fm = self._render_from_latents(sampled_x_fm, batch)

                unnormalized_sampled_dict = self.unnormalize_latents_v2(normalized_latents=sampled_x_fm)
                est_rgb_fm = self._render_from_latents(
                    unnormalized_latent_dict=unnormalized_sampled_dict,
                    batch=batch,
                )

                rgb_est_fm_gathered = self.gather_images_from_all_global_ranks(
                    images=est_rgb_fm,
                    new_width_px=self.optim_config["fid_width_px"],
                    new_height_px=self.optim_config["fid_height_px"],
                )
                rgb_est_fm_gathered = rgb_est_fm_gathered.detach().cpu() if rgb_est_fm_gathered is not None else None
                if self.global_rank == 0:
                    self.validation_rgb_est.append(rgb_est_fm_gathered)

                # plot xyz if xyz is part of the latent
                if unnormalized_sampled_dict.get("xyz", None) is not None:
                    if self.global_rank == 0:
                        num_to_plot = 4
                        tensorboard_logger: SummaryWriter = self.loggers[0].experiment

                        # sampled point cloud
                        tensorboard_logger.add_mesh(
                            tag=f"valid_sampled_x/{batch_idx}",
                            vertices=unnormalized_sampled_dict["xyz"][:num_to_plot].float(),  # (b, nl, 3)
                            colors=None,
                            global_step=self.trainer.global_step,
                        )

            elif self.mode in ["af", "af+fd"]:
                alpha_mode = out_dict.get("alpha_mode", None)
                assert alpha_mode is not None

                # Flow matching sampling (instantaneous velocity + ODE) → validation_rgb_est
                sampled_x_fm = self.imf_instantaneous_sampling(
                    x0=x0,
                    use_ema=self.eval_ema,
                    cfg_scale=self.cfg_scale,
                    cond_tokens=cond_tokens,
                    num_steps=self.optim_config.get("stg_fm_sampling_steps", 100),
                    method=self.optim_config.get("stg_fm_sampling_method", "euler"),
                )  # (b, nl, dl)
                # sampled_x_fm = self.unnormalize_latents(sampled_x_fm)
                # est_rgb_fm = self._render_from_latents(sampled_x_fm, batch)

                unnormalized_sampled_dict = self.unnormalize_latents_v2(normalized_latents=sampled_x_fm)
                est_rgb_fm = self._render_from_latents(
                    unnormalized_latent_dict=unnormalized_sampled_dict,
                    batch=batch,
                )

                rgb_est_fm_gathered = self.gather_images_from_all_global_ranks(
                    images=est_rgb_fm,
                    new_width_px=self.optim_config["fid_width_px"],
                    new_height_px=self.optim_config["fid_height_px"],
                )
                rgb_est_fm_gathered = rgb_est_fm_gathered.detach().cpu() if rgb_est_fm_gathered is not None else None
                if self.global_rank == 0:
                    self.validation_rgb_est.append(rgb_est_fm_gathered)

                # plot xyz if xyz is part of the latent
                if unnormalized_sampled_dict.get("xyz", None) is not None:
                    if self.global_rank == 0:
                        num_to_plot = 4
                        tensorboard_logger: SummaryWriter = self.loggers[0].experiment

                        # sampled point cloud
                        tensorboard_logger.add_mesh(
                            tag=f"valid_sampled_x/{batch_idx}",
                            vertices=unnormalized_sampled_dict["xyz"][:num_to_plot].float(),  # (b, nl, 3)
                            colors=None,
                            global_step=self.trainer.global_step,
                        )
                        # reference point cloud
                        tensorboard_logger.add_mesh(
                            tag=f"valid_ref_x/{batch_idx}",
                            vertices=batch["point_xyz_w"][
                                :num_to_plot, : unnormalized_sampled_dict["xyz"].size(1)
                            ].float(),
                            colors=None,
                            global_step=self.trainer.global_step,
                        )

                # Mean flow sampling (1-step distilled) → validation_rgb_est_mf
                if alpha_mode in ["meanflow", "consistency"]:
                    self.validation_use_mf = True  # all ranks set this consistently
                    sampled_x_mf = self.imf_sampling(
                        x0=x0,
                        use_ema=self.eval_ema,
                        cfg_scale=self.cfg_scale,
                        cond_tokens=cond_tokens,
                        num_steps=self.optim_config.get("stg_mf_sampling_steps", 1),
                        method=self.optim_config.get("stg_mf_sampling_method", "euler"),
                    )  # (b, nl, dl)
                    # sampled_x_mf = self.unnormalize_latents(sampled_x_mf)
                    # est_rgb_mf = self._render_from_latents(sampled_x_mf, batch)

                    unnormalized_sampled_dict = self.unnormalize_latents_v2(normalized_latents=sampled_x_mf)
                    est_rgb_mf = self._render_from_latents(
                        unnormalized_latent_dict=unnormalized_sampled_dict,
                        batch=batch,
                    )

                    rgb_est_mf_gathered = self.gather_images_from_all_global_ranks(
                        images=est_rgb_mf,
                        new_width_px=self.optim_config["fid_width_px"],
                        new_height_px=self.optim_config["fid_height_px"],
                    )
                    rgb_est_mf_gathered = (
                        rgb_est_mf_gathered.detach().cpu() if rgb_est_mf_gathered is not None else None
                    )
                    if self.global_rank == 0:
                        self.validation_rgb_est_mf.append(rgb_est_mf_gathered)

                    # plot xyz if xyz is part of the latent
                    if unnormalized_sampled_dict.get("xyz", None) is not None:
                        if self.global_rank == 0:
                            num_to_plot = 4
                            tensorboard_logger: SummaryWriter = self.loggers[0].experiment

                            # sampled point cloud
                            tensorboard_logger.add_mesh(
                                tag=f"valid_sampled_x_mf/{batch_idx}",
                                vertices=unnormalized_sampled_dict["xyz"][:num_to_plot].float(),  # (b, nl, 3)
                                colors=None,
                                global_step=self.trainer.global_step,
                            )
                            # reference point cloud
                            tensorboard_logger.add_mesh(
                                tag=f"valid_ref_x/{batch_idx}",
                                vertices=batch["point_xyz_w"][
                                    :num_to_plot, : unnormalized_sampled_dict["xyz"].size(1)
                                ].float(),
                                colors=None,
                                global_step=self.trainer.global_step,
                            )

            elif self.mode == "fd":
                sampled_x_mf = self.imf_sampling(
                    x0=x0,
                    use_ema=self.eval_ema,
                    cfg_scale=self.cfg_scale,
                    cond_tokens=cond_tokens,
                    num_steps=1,
                    method="euler",
                )  # (b, nl, dl)
                # sampled_x_mf = self.unnormalize_latents(sampled_x_mf)
                # est_rgb_mf = self._render_from_latents(sampled_x_mf, batch)

                unnormalized_sampled_dict = self.unnormalize_latents_v2(normalized_latents=sampled_x_mf)
                est_rgb_mf = self._render_from_latents(
                    unnormalized_latent_dict=unnormalized_sampled_dict,
                    batch=batch,
                )

                rgb_est_mf_gathered = self.gather_images_from_all_global_ranks(
                    images=est_rgb_mf,
                    new_width_px=self.optim_config["fid_width_px"],
                    new_height_px=self.optim_config["fid_height_px"],
                )
                rgb_est_mf_gathered = rgb_est_mf_gathered.detach().cpu() if rgb_est_mf_gathered is not None else None
                if self.global_rank == 0:
                    self.validation_rgb_est.append(rgb_est_mf_gathered)

                # plot xyz if xyz is part of the latent
                if unnormalized_sampled_dict.get("xyz", None) is not None:
                    if self.global_rank == 0:
                        num_to_plot = 4
                        tensorboard_logger: SummaryWriter = self.loggers[0].experiment

                        # sampled point cloud
                        tensorboard_logger.add_mesh(
                            tag=f"valid_sampled_x_mf/{batch_idx}",
                            vertices=unnormalized_sampled_dict["xyz"][:num_to_plot].float(),  # (b, nl, 3)
                            colors=None,
                            global_step=self.trainer.global_step,
                        )
                        # reference point cloud
                        tensorboard_logger.add_mesh(
                            tag=f"valid_ref_x/{batch_idx}",
                            vertices=batch["point_xyz_w"][
                                :num_to_plot, : unnormalized_sampled_dict["xyz"].size(1)
                            ].float(),
                            colors=None,
                            global_step=self.trainer.global_step,
                        )

            else:
                raise NotImplementedError(self.mode)

        return loss

    @torch.no_grad()
    def predict_step(
        self,
        batch: T.Dict[str, T.Any],
        batch_idx: int,
        dataloader_idx: int = 0,
    ):
        """a dummy predict step"""
        pass

    def _compute_and_broadcast_fid(
        self,
        rgb_gt: T.Optional[torch.Tensor],  # (n*b, q, h, w, 3) uint8 on rank 0, None elsewhere
        rgb_est: T.Optional[torch.Tensor],  # (n*b, q, h, w, 3) uint8 on rank 0, None elsewhere
    ) -> T.Dict[str, float]:
        """Compute FID/KID on rank 0 and broadcast to all ranks.

        Args:
            rgb_gt: Ground truth images (only on rank 0). (n*b, q, h, w, 3)
            rgb_est: Estimated images (only on rank 0). (n*b, q, h, w, 3)

        Returns:
            Dict with "fid" and "kid" keys on all ranks.
        """
        if self.global_rank == 0:
            b, q, h, w, _3 = rgb_gt.shape
            print(f"(rank {self.global_rank}) compute fid\n", flush=True)
            mdict = self.compute_gen_metrics_given_imgs(
                rgb_gt=rgb_gt.reshape(-1, h, w, 3),  # (bq, h, w, 3) uint8
                rgb_est=rgb_est.reshape(-1, h, w, 3),  # (bq, h, w, 3) uint8
            )
        else:
            mdict = dict()

        if dist.is_initialized():
            metric_keys = ["fid", "kid"]
            if self.global_rank == 0:
                metric_tensor = torch.tensor([mdict[k] for k in metric_keys], dtype=torch.float, device=self.device)
            else:
                metric_tensor = torch.zeros(len(metric_keys), dtype=torch.float, device=self.device)
            dist.broadcast(metric_tensor, src=0)
            mdict = {k: metric_tensor[i].item() for i, k in enumerate(metric_keys)}

        return mdict

    def _reset_validation_buffers(self) -> None:
        """Clear every validation image buffer.

        Stale entries sitting in front of fresh ones make the `[:num_samples_to_plot]` slices
        pair estimates against the wrong ground truth (see the sanity-check note in
        on_validation_epoch_end).
        """
        self.validation_rgb_gt = []
        self.validation_rgb_est = []
        self.validation_rgb_est_mf = []
        self.validation_use_mf = False
        self.validation_rgb_est_grid = {cell: [] for cell in self.multiview_cells}
        self.validation_rgb_est_mf_grid = {cell: [] for cell in self.multiview_cells}

    def _log_cell_fid(
        self,
        rgb_gt: T.Optional[torch.Tensor],  # (n*b, q, h, w, 3) uint8 on rank 0, None elsewhere
        rgb_est: T.Optional[torch.Tensor],  # (n*b, q, h, w, 3) uint8 on rank 0, None elsewhere
        tag: str = "",
        prog_bar: bool = False,
    ) -> None:
        """Compute FID/KID and log under `valid/{fid,kid}` (empty tag) or `..._{tag}`.

        `_compute_and_broadcast_fid` is collective, so every rank must reach this in the same
        order -- hence callers loop over the config, not over which buffers are non-empty.
        """
        mdict = self._compute_and_broadcast_fid(rgb_gt, rgb_est)
        for name in ["fid", "kid"]:
            val = mdict.get(name, None)
            if val is None:
                continue
            self.log(
                f"valid/{name}_{tag}" if tag else f"valid/{name}",
                val,
                on_epoch=True,
                on_step=False,
                logger=True,
                prog_bar=prog_bar,
                rank_zero_only=False,
                batch_size=1,
                sync_dist=False,  # identical on every rank after the broadcast
                add_dataloader_idx=False,
            )

    def _multiview_on_validation_epoch_end(self) -> None:
        """Per-cell FID plus the per-cell TensorBoard panels for the (k x camera) grid."""
        # Whether anything was collected is a rank-0 fact (only rank 0 receives the gathers),
        # but every rank has to agree before entering the collective FID below.
        has_data = 1 if (self.global_rank == 0 and len(self.validation_rgb_gt) > 0) else 0
        if dist.is_initialized():
            flag = torch.tensor([has_data], dtype=torch.int64, device=self.device)
            dist.broadcast(flag, src=0)
            has_data = int(flag.item())
        if not has_data:
            return

        # Cat once per buffer; the panel loop below reuses these rather than re-catting ~50 MB
        # per cell. Every cell is appended on the same batches as validation_rgb_gt, so on
        # rank 0 they all hold the same number of entries.
        if self.global_rank == 0:
            rgb_gt = torch.cat(self.validation_rgb_gt, dim=0)  # (n*b, q, h, w, 3) uint8
            est = {cell: torch.cat(v, dim=0) for cell, v in self.validation_rgb_est_grid.items() if v}
            est_mf = {cell: torch.cat(v, dim=0) for cell, v in self.validation_rgb_est_mf_grid.items() if v}
        else:
            rgb_gt = None
            est = {}
            est_mf = {}

        for cell in self.multiview_cells:
            tag = self.multiview_cell_tag(k=cell[0], keep_camera=cell[1])
            if self.global_rank == 0:
                assert est[cell].shape == rgb_gt.shape, f"{tag}: {est[cell].shape=}, {rgb_gt.shape=}"
            self._log_cell_fid(rgb_gt=rgb_gt, rgb_est=est.get(cell), tag=tag)

        if self.validation_use_mf:
            for cell in self.multiview_cells:
                tag = self.multiview_cell_tag(k=cell[0], keep_camera=cell[1])
                self._log_cell_fid(rgb_gt=rgb_gt, rgb_est=est_mf.get(cell), tag=f"mf_{tag}")

        if self.global_rank != 0:
            return

        num_samples_to_plot = 8
        num_views_to_plot = 4
        rgb_gt_vis = rgb_gt[:num_samples_to_plot, :num_views_to_plot]  # (N, q', h, w, 3) uint8
        n_vis = rgb_gt_vis.shape[0]
        max_k = max(k for k, _ in self.multiview_cells)

        try:
            tensorboard_logger: SummaryWriter = self.loggers[0].experiment
        except Exception:
            return

        for cell in self.multiview_cells:
            k, keep_camera = cell
            tag = self.multiview_cell_tag(k=k, keep_camera=keep_camera)
            try:
                # The cond views a cell saw are the first k GT views (same tensor, same
                # resize), padded to max_k with black so panels for different k stay
                # spatially aligned in TensorBoard and can be flipped through as a sequence.
                cond_k = rgb_gt[:n_vis, :k]  # (N, k, h, w, 3)
                if k < max_k:
                    pad = torch.zeros(n_vis, max_k - k, *cond_k.shape[-3:], dtype=cond_k.dtype)
                    cond_k = torch.cat([cond_k, pad], dim=1)  # (N, max_k, h, w, 3)
                _b, _q, _h, _w, _d = cond_k.shape
                tensorboard_logger.add_images(
                    tag=f"validation/multiview_{tag}_cond_{self.global_rank}",
                    img_tensor=cond_k.reshape(_b * _q, _h, _w, _d),
                    dataformats="NHWC",
                    global_step=self.trainer.global_step,
                )

                for slot, buffers in [("fm", est), ("mf", est_mf)]:
                    if cell not in buffers:
                        continue
                    est_vis = buffers[cell][:num_samples_to_plot, :num_views_to_plot]
                    _b, _q, _h, _w, _d = est_vis.shape
                    img_vis = torch.cat(
                        [
                            est_vis.reshape(_b * _q, _h, _w, _d),
                            rgb_gt_vis.reshape(_b * _q, _h, _w, _d),
                        ],
                        dim=-2,
                    )  # (N*q', h, w*2, 3) est | gt
                    tensorboard_logger.add_images(
                        tag=f"validation/multiview_{tag}_{slot}_{self.global_rank}",
                        img_tensor=img_vis,
                        dataformats="NHWC",
                        global_step=self.trainer.global_step,
                    )
            except Exception:
                pass

    def on_validation_epoch_end(self):
        # Skip the broadcast entirely if we are just sanity checking
        if self.trainer.sanity_checking:
            print(f"[Rank {self.global_rank}] Skipping broadcast during sanity check.")
            # Reset the buffers here too. The normal cleanup lives at the end of this
            # method, which this early return skips -- so without this the sanity-check
            # renders leak into the first real validation epoch. GT/FM are appended on
            # every sampling batch but MF is gated on alpha_mode in {meanflow,
            # consistency}; at the sanity step alpha_mode is "flow_matching", so MF gets
            # 0 appends while GT/FM get 2. The stale GT/FM entries then sit in front of
            # the fresh ones, so the [:num_samples_to_plot] slice pairs MF (fresh)
            # against GT (stale) -- the unpaired gs_render_mf. FM stays paired only
            # because it grows in lockstep with GT.
            self._reset_validation_buffers()
            return

        # Multi-view grid: the single-view buffers below were never populated, so its FID
        # would be computed over empty tensors. `finally` guarantees the reset even if a
        # cell's FID raises, which otherwise leaks stale renders into the next epoch.
        if self.multiview_cells:
            try:
                self._multiview_on_validation_epoch_end()
            finally:
                self._reset_validation_buffers()
            return

        if self.global_rank == 0:
            rgb_gt = torch.cat(self.validation_rgb_gt, dim=0)  # (n*b, q, h, w, 3) uint8
            rgb_est = torch.cat(self.validation_rgb_est, dim=0)  # (n*b, q, h, w, 3) uint8
            assert rgb_gt.shape == rgb_est.shape, f"{rgb_gt.shape=}, {rgb_est.shape=}"
        else:
            rgb_gt = None
            rgb_est = None

        # FM FID (always available — FM results in flow_matching mode, instantaneous ODE in imf mode)
        self._log_cell_fid(rgb_gt=rgb_gt, rgb_est=rgb_est, prog_bar=True)

        # Mean flow FID (IMF mode only)
        if self.validation_use_mf:
            if self.global_rank == 0:
                rgb_est_mf = torch.cat(self.validation_rgb_est_mf, dim=0)  # (n*b, q, h, w, 3) uint8
            else:
                rgb_est_mf = None
            self._log_cell_fid(rgb_gt=rgb_gt, rgb_est=rgb_est_mf, tag="mf", prog_bar=True)

        # Visualize samples on rank 0
        if self.global_rank == 0:
            num_samples_to_plot = 8
            num_views_to_plot = 4
            rgb_gt_vis = rgb_gt[:num_samples_to_plot, :num_views_to_plot]  # (b', q', h, w, 3) uint8

            try:
                tensorboard_logger: SummaryWriter = self.loggers[0].experiment

                # FM samples (or flow_matching mode)
                rgb_est_vis = rgb_est[:num_samples_to_plot, :num_views_to_plot]
                _b, _q, _h, _w, _d = rgb_est_vis.shape
                img_vis = torch.cat(
                    [
                        rgb_est_vis.reshape(_b * _q, _h, _w, _d),
                        rgb_gt_vis.reshape(_b * _q, _h, _w, _d),
                    ],
                    dim=-2,
                )  # (b'*q', h, w*2, d), uint8
                tensorboard_logger.add_images(
                    tag=f"validation/gs_render_{self.global_rank}",
                    img_tensor=img_vis,
                    dataformats="NHWC",
                    global_step=self.trainer.global_step,
                )

                # Mean flow samples (IMF mode only)
                if len(self.validation_rgb_est_mf) > 0:
                    rgb_est_mf_vis = rgb_est_mf[:num_samples_to_plot, :num_views_to_plot]
                    _b, _q, _h, _w, _d = rgb_est_mf_vis.shape
                    img_vis_mf = torch.cat(
                        [
                            rgb_est_mf_vis.reshape(_b * _q, _h, _w, _d),
                            rgb_gt_vis.reshape(_b * _q, _h, _w, _d),
                        ],
                        dim=-2,
                    )
                    tensorboard_logger.add_images(
                        tag=f"validation/gs_render_mf_{self.global_rank}",
                        img_tensor=img_vis_mf,
                        dataformats="NHWC",
                        global_step=self.trainer.global_step,
                    )

            except Exception:
                pass

        # clean up data for the current validation
        self._reset_validation_buffers()

    @torch.no_grad()
    def gather_images_from_all_global_ranks(
        self,
        images: torch.Tensor,  # (b, q, h, w, 3rgb) [0, 1] or (b, h, w, 3rgb) [0, 1]
        new_width_px: int,
        new_height_px: int,
    ):
        """
        Gatheer images from all ranks
        Args:
            images:
                (b, q, h, w, 3rgb), same shape across all ranks
            new_width_px:
                int, the resolution we will resize the image to
            new_height_px:
                int, the resolution we will resize the image to
        Returns:
             (only on rank 0): Tensor of shape
                (b * world_size, q, h, w, 3rgb)  uint8
                (b * world_size, h, w, 3rgb)  uint8
        """

        *b_shape, h, w, _3rgb = images.shape
        b = math.prod(b_shape)

        if h != new_height_px or w != new_width_px:
            images = torch.nn.functional.interpolate(
                input=images.reshape(b, h, w, 3).permute(0, 3, 1, 2),  # (b, 3, h, w) [0, 1]
                size=(new_height_px, new_width_px),
                mode="bilinear",
                align_corners=False,
            )
            assert images.shape == (b, 3, new_height_px, new_width_px)
            images = images.permute(0, 2, 3, 1).reshape(
                *b_shape, new_height_px, new_width_px, 3
            )  # (b, q, h, w, 3) [0, 1]

        # convert to uint8 to save memory
        local_uint8 = (images.clamp(min=0, max=1) * 255).to(torch.uint8)  # (b, q, h, w, 3rgb) uint8

        local_uint8: torch.Tensor = local_uint8.to(
            device=self.device,
            non_blocking=True,
        ).contiguous()  # (b, q, h, w, 3rgb) uint8

        if not dist.is_initialized():
            return local_uint8  # (b, q, h, w, 3rgb) uint8

        # get world size
        world_size = dist.get_world_size()

        # Prepare receive buffers
        gather_list = (
            [torch.empty_like(local_uint8) for _ in range(world_size)] if self.global_rank == 0 else None
        )  # (world_size,) list.  each is (b, q, h, w, 3rgb)

        # gather from
        dist.gather(local_uint8, gather_list=gather_list, dst=0)

        if self.global_rank == 0:
            return torch.cat(gather_list, dim=0)  # (b * world_size, q, h, w, 3rgb) uint8
        else:
            return None

    def compute_gen_metrics_given_imgs(
        self,
        *,
        rgb_gt: torch.Tensor,  # (b, h, w, 3) uint8, premultiplied, black bg
        rgb_est: torch.Tensor,  # (b, h, w, 3) uint8, premultiplied, black bg
    ):
        from cleanfid import fid  # training-only: validation FID / KID

        assert self.global_rank == 0, f"{self.global_rank=}"
        assert (rgb_gt.ndim == 4) and (rgb_gt.shape[3] == 3), f"{rgb_gt.shape=}"
        b, h, w, _3 = rgb_gt.shape
        assert rgb_est.shape[1:] == (h, w, 3), f"{rgb_est.shape=}"

        assert rgb_gt.dtype == torch.uint8, f"{rgb_gt.dtype=}"
        assert rgb_est.dtype == torch.uint8, f"{rgb_est.dtype=}"
        rgb_gt_np = rgb_gt.cpu().numpy()
        rgb_est_np = rgb_est.cpu().numpy()

        repo_root = pathlib.Path(__file__).parent.parent
        run_dir = repo_root / f"step_{self.global_step}"
        if run_dir.exists():
            shutil.rmtree(run_dir)
        root_gt = run_dir / "gt"
        root_est = run_dir / "est"
        root_gt.mkdir(parents=True, exist_ok=True)
        root_est.mkdir(parents=True, exist_ok=True)

        for tmp_i, tmp_img in enumerate(rgb_gt_np):
            PIL.Image.fromarray(tmp_img).save(root_gt / f"rank_{self.local_rank}_i_{tmp_i}.png")

        for tmp_i, tmp_img in enumerate(rgb_est_np):
            PIL.Image.fromarray(tmp_img).save(root_est / f"rank_{self.local_rank}_i_{tmp_i}.png")

        n_gt = len(list(root_gt.glob("*.png")))
        n_est = len(list(root_est.glob("*.png")))

        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

        metric_fid = fid.compute_fid(
            fdir1=str(root_gt),
            fdir2=str(root_est),
            num_workers=0,  # NOTE: important! avoids spawning multiprocessing dataloaders when computing FID
            batch_size=32,
            verbose=True,
            # Equally important, and for the same reason. This runs on RANK 0 ONLY, and
            # cleanfid defaults to `use_dataparallel=True`, which wraps Inception in
            # `torch.nn.DataParallel` and replicates it onto EVERY visible device -- so this
            # rank opens a CUDA context and a model replica on the GPUs the other ranks are
            # training on. Measured on 8xB200: 1,732 MiB per foreign device, 12.1 GB across
            # the node, and the context outlives the call.
            use_dataparallel=False,
        )  # float

        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

        metric_kid = fid.compute_kid(
            fdir1=str(root_gt),
            fdir2=str(root_est),
            num_workers=0,  # NOTE: important! avoids spawning multiprocessing dataloaders when computing FID
            batch_size=32,
            verbose=True,
            use_dataparallel=False,  # see compute_fid above
        )  # float

        if run_dir.exists():
            shutil.rmtree(run_dir)

        return dict(
            fid=metric_fid,  # float
            kid=metric_kid,  # float
            n_gt=n_gt,  # int
            n_est=n_est,  # int
        )

    def on_before_backward(self, loss: torch.Tensor) -> None:
        if self.velocity_estimator_ema:
            self.velocity_estimator_ema.update(self.velocity_estimator)
        if self.velocity_estimator_ema_target:
            self.velocity_estimator_ema_target.update(self.velocity_estimator)
        # Same hook as the DiT's EMA so both advance on identical schedules (per micro-batch,
        # so more than once per optimizer step when accumulating -- consistency is what matters).
        if self.view_idx_embed_ema:
            self.view_idx_embed_ema.update(self.view_idx_embed)

    def configure_optimizers(self):
        """construct optimizer"""

        lr = self.optim_config["lr"]
        optimizer = torch.optim.AdamW(
            self.parameters(),
            lr=lr,
            weight_decay=self.optim_config["weight_decay"],
            betas=(self.optim_config["beta1"], self.optim_config["beta2"]),
        )
        if self.optim_config["lr_scheduler_config"] is None:
            return optimizer

        scheduler = config_utils.instantiate_from_config(
            config=self.optim_config["lr_scheduler_config"],
            optimizer=optimizer,
            last_epoch=self.trainer.global_step - 1,  # total number of batches
        )

        # plot lr schedule in command line
        if self.trainer.local_rank == 0 and self.optim_config["plot_lr"]:
            print("plotting learning rate:", flush=True)
            pl_utils.plot_lr_schedule(
                optimizer=optimizer,
                scheduler=scheduler,
                num_iters=int(1e6),
            )

        return {
            "optimizer": optimizer,
            "lr_scheduler": {
                "scheduler": scheduler,
                "interval": "step",
                "frequency": 1,
            },
        }
