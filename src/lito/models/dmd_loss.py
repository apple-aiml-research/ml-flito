#
# For licensing see accompanying LICENSE file.
# Copyright (C) 2026 Apple Inc. All Rights Reserved.
#
# Distribution Matching Distillation (DMD) gradient: an estimator of
# grad_theta KL(q || p) for an IMPLICIT generator distribution q and a reference
# diffusion / flow model p.
#
# References:
#   Yin et al., "One-step Diffusion with Distribution Matching Distillation",
#       CVPR 2024, arXiv:2311.18828.  (The estimator implemented here.)
#   Yin et al., "Improved Distribution Matching Distillation for Fast Image
#       Synthesis", NeurIPS 2024, arXiv:2405.14867.  (DMD2: drops the regression
#       term, adds a GAN loss, and uses a 5:1 fake-score:generator update ratio.)
#
# WHY THIS ESTIMATOR EXISTS. A generator that maps noise to data through a
# deterministic ODE defines a distribution q only implicitly: there is no density
# to evaluate, so KL(q || p) cannot be computed directly. DMD sidesteps that by
# noting that the GRADIENT of the reverse KL depends on q only through its score,
# and a score can be learned by fitting a diffusion model to q's own samples. So
# the caller supplies two denoisers -- one for the reference p, one fitted to q --
# and this class turns their disagreement into a gradient.
#
# This module is deliberately model-agnostic: it takes the two denoisers as
# CALLABLES and knows nothing about LiTo, so it is reusable for any implicit q and
# any reference p. See the class docstring for the two assumptions it does make.

import typing as T

import torch
from torch import nn
import torch.nn.functional as F

#: How the score difference is scaled. See ``DMDLoss`` for the derivation.
#:   "dmd_abs_mean" -- 1 / mean|mu_real - x|. Appendix B, Algorithm 2 of the paper
#:                     (the reference implementation), which drops Eq. 7's alpha_t.
#:   "dmd_paper"    -- alpha_t / mean|mu_real - x|. Eq. 7 and Eq. 8 combined,
#:                     literally. Attenuates at high noise.
#:   "none"         -- 1; for debugging and for the analytic unit tests.
WEIGHT_MODES: T.FrozenSet[str] = frozenset({"dmd_abs_mean", "dmd_paper", "none"})

#: Probability paths this module knows how to noise along. Only the linear
#: (rectified flow) path is implemented; see ``DMDLoss`` on why the assumption is
#: load-bearing and where exactly it enters.
PATHS: T.FrozenSet[str] = frozenset({"linear"})


def x1_from_velocity(
    x_t: torch.Tensor,
    t: torch.Tensor,
    v: torch.Tensor,
) -> torch.Tensor:
    """Denoised prediction ``E[x_1 | x_t]`` from a velocity prediction.

    LiTo / rectified-flow convention: ``t = 0`` is noise, ``t = 1`` is data,

        x_t = (1 - t) * eps + t * x_1,      eps ~ N(0, I)
        v   = d x_t / dt = x_1 - eps

    from which the conversion is EXACT (not an approximation):

        x_t + (1 - t) * v
          = (1 - t) * eps + t * x_1 + (1 - t) * (x_1 - eps)
          = t * x_1 + (1 - t) * x_1
          = x_1

    This identity is specific to the linear path (``alpha_t = t``,
    ``sigma_t = 1 - t``). A cosine / VP path has different coefficients, so this
    helper must not be reused for one.

    Args:
        x_t:
            (b, nl, dl), noised state.
        t:
            (b,), time in [0, 1]. Broadcast over the trailing dims.
        v:
            (b, nl, dl), predicted velocity at ``(x_t, t)``.

    Returns:
        (b, nl, dl), the denoised prediction ``E[x_1 | x_t]``.
    """
    t_b = t.reshape(-1, *([1] * (x_t.ndim - 1)))  # (b, 1, 1)
    return x_t + (1.0 - t_b) * v  # (b, nl, dl)


class DMDLoss(nn.Module):
    """Compute KL-divergence between an generator q (trainable) and a reference p (frozen).
    I.e., KL(q || p).  Only the gradient matches, not the KL divergence itself.

    Produces a scalar whose gradient w.r.t. the generator's sample is the DMD
    estimate of ``grad KL(q || p)``, so adding it to an objective regularizes q
    toward p. Nothing here has parameters; it is an ``nn.Module`` for consistency
    with the sibling loss modules and so a future variant can hold buffers (e.g. a
    running normalizer).

    THE MATH
    --------
    Verified against arXiv:2311.18828 Eq. 7 and Eq. 8 (v4). For a Gaussian path
    ``x_t = alpha_t * x + sigma_t * eps`` with ``eps ~ N(0, I)``, where ``x`` is the
    clean generator sample, the score of the marginal relates to the denoised
    prediction ``mu = E[x | x_t]`` by

        score(x_t) = -(x_t - alpha_t * mu) / sigma_t^2

    so the difference of two models' scores is a difference of their denoised
    predictions, up to a positive scalar:

        s_fake - s_real = alpha_t * (mu_fake - mu_real) / sigma_t^2

    The paper's estimator is

        Eq. 7:  grad_theta D_KL ~ E[ w_t * alpha_t * (s_fake - s_real) * dG/dtheta ]
        Eq. 8:  w_t = sigma_t^2 / alpha_t * CS / || mu_real(x_t, t) - x ||_1

    NOTE the two details that are easy to get wrong, and that this implementation
    was corrected for:

      * Eq. 7 multiplies by ``w_t * alpha_t``, NOT by ``w_t`` alone.
      * Eq. 8's L1 is against ``x``, the CLEAN generator sample -- not against
        ``x_t``. (Appendix B, Algorithm 2: ``abs(x - pred_real_image).mean(...)``.)

    Combining them, the ``sigma_t^2`` cancels and one ``alpha_t`` survives in the
    NUMERATOR:

        w_t * alpha_t * (s_fake - s_real)
          = (sigma_t^2 / alpha_t) * (CS / ||.||_1) * alpha_t * alpha_t * (mu_fake - mu_real) / sigma_t^2
          = alpha_t * (CS / ||.||_1) * (mu_fake - mu_real)
          = alpha_t * (mu_fake - mu_real) / mean| mu_real - x |

    using ``CS / ||v||_1 == 1 / mean|v|``. That is ``weight_mode="dmd_paper"``, and
    because ``alpha_t = t`` on the linear path it ATTENUATES the gradient at high
    noise (small t).

    Appendix B's Algorithm 2 drops that ``alpha_t`` -- the appendix says the
    implemented weighting "diverges slightly" from Eq. 8 -- giving

        grad = (mu_fake - mu_real) / mean| mu_real - x |

    which is ``weight_mode="dmd_abs_mean"``, the default here for parity with the
    reference implementation. The two differ by a factor of ``t``.

    DIRECTION (sanity check worth keeping in mind)
    ---------------------------------------------
    Gradient DESCENT on the returned scalar moves ``x_1`` by ``-grad``, i.e. by
    ``+(mu_real - mu_fake) / w`` -- toward the reference model's denoised
    prediction and away from the generator's own. That is the intended pull.
    ``tests/lito/models/test_dmd_loss.py`` asserts this sign explicitly, because a
    flipped sign produces a plausible-looking loss curve and a diverging model.

    THE SURROGATE
    -------------
    The gradient is delivered through

        loss = 0.5 * mse(x_1, (x_1 - grad).detach())

    whose gradient w.r.t. ``x_1`` is exactly ``grad / x_1.numel()``, while
    remaining a loggable scalar. The ``mse`` uses ``reduction="mean"``, so the
    magnitude scales as ``1 / (b * nl * dl)`` just like any other mean-reduced
    loss -- which is what makes a config weight composable with a mean-reduced
    reconstruction loss. It also means the weight is tied to the latent shape:
    changing ``nl`` or ``dl`` changes the effective strength.

    TWO ASSUMPTIONS, BOTH LOAD-BEARING
    ----------------------------------
    1. **Gaussian corruption noise.** ``score = -E[eps|x_t] / sigma_t`` holds
       because ``p(x_t | x_1)`` is Gaussian. With non-Gaussian corruption the
       score does not take this form at all.
    2. **The linear path.** It fixes ``alpha_t = t``, ``sigma_t = 1 - t``, and so
       enters in exactly two places: how ``x_t`` is built here, and
       ``x1_from_velocity`` in the caller's denoisers. ``path`` currently accepts
       only ``"linear"`` so a future cosine / VP path is an additive change that
       cannot be applied silently.

    Note the estimator is robust to getting the ``alpha_t / sigma_t^2`` factor
    wrong -- it is absorbed by ``w`` -- but NOT to getting ``x_t`` or the
    ``mu`` conversion wrong, since those change the direction.

    PRECISION
    ---------
    All arithmetic here runs with autocast DISABLED and the denoisers' outputs
    cast to fp32. The denoisers are free to run their networks in bf16 internally
    (and should). This mirrors the ODE rollout's discipline -- fp32 state, bf16
    network -- and matters concretely: ``w`` is a mean over ``nl * dl`` elements
    that then DIVIDES the gradient, which is exactly where bf16 loses precision.

    MEMORY / CHUNKING
    -----------------
    ``num_t_samples`` costs FLOPs linearly but also multiplies peak activation
    memory in the two score networks, since all ``num_t_samples * b`` rows go
    through them in one call. ``max_t_chunk_size`` bounds that call size.

    Chunking is EXACTLY equivalent, not an approximation, and the reason is worth
    stating: every step from ``x_t`` to ``grad`` is per-row. ``_gradient_scale``
    reduces with ``mean(dim=(1, 2))`` to ``(n, 1, 1)``, so no row's scale depends
    on another's. The only cross-row reduction is the average over draws, and a
    sum-then-divide accumulated across chunks is that same average.

    Two caveats, both real but neither a correctness problem:

    - ``t`` is drawn for all rows up front, so the set of times is chunk-invariant.
      The corruption NOISE is not: per-chunk ``randn`` consumes the generator
      differently, so two runs differing only in ``max_t_chunk_size`` are not
      bit-comparable. The estimator is unbiased either way -- noise is an i.i.d.
      nuisance draw -- so this is a reproducibility footnote.
    - On GPU, a different call batch size can select different matmul / attention
      kernels, which perturbs the last bits independently of the above.

    Chunking also REMOVES an allocation: at ``max_t_chunk_size=1`` there is nothing
    to repeat, so the ``(num_t_samples * b, nl, dl)`` copy of ``x_1`` never exists.
    """

    def __init__(
        self,
        t_min: float = 0.02,
        t_max: float = 0.98,
        num_t_samples: int = 1,
        max_t_chunk_size: int = -1,
        weight_mode: str = "dmd_abs_mean",
        path: str = "linear",
        eps: float = 1e-8,
    ):
        """
        Args:
            t_min:
                Lower end of the sampled time range. Bounded away from 0 because
                at ``t -> 0`` the state is nearly pure noise and the denoised
                prediction carries almost no information about this sample.
            t_max:
                Upper end. Bounded away from 1 for a sharper reason: at ``t -> 1``
                there is almost no noise, so ``mu_real -> x`` and the normalizer
                ``mean|mu_real - x| -> 0``, making the gradient explode. ``eps``
                guards the residual case; this keeps it from being the common one.
            num_t_samples:
                Timesteps drawn per generator sample, averaged. Pure variance
                reduction, and cheap in FLOPs: extra draws reuse the SAME ``x_1``, so
                they cost ``2 * num_t_samples`` denoiser forwards against the tens of
                network evaluations the caller already spent producing ``x_1``.
                Averaging the gradients is equivalent to averaging that many
                surrogates (the surrogate is linear in ``grad``), so this costs one
                ``mse`` either way. It is not free in MEMORY, though -- see
                ``max_t_chunk_size``.
            max_t_chunk_size:
                Upper bound on how many of the ``num_t_samples`` draws are handed to
                each denoiser in ONE call, in units of DRAWS -- so the batch a
                denoiser sees is ``max_t_chunk_size * b`` rows. ``-1`` (default) means
                no bound: all draws in one call, which is the historical behavior and
                is bit-identical to it. Values above ``num_t_samples`` are clamped.

                This exists because ``num_t_samples`` multiplies peak activation
                memory in the score networks. Chunking is exactly equivalent rather
                than an approximation -- see MEMORY / CHUNKING in the class docstring
                -- and trades ``num_t_samples / max_t_chunk_size`` times more denoiser
                calls for that memory.
            weight_mode:
                One of ``WEIGHT_MODES``. ``"dmd_abs_mean"`` (default) matches the
                paper's reference implementation; ``"dmd_paper"`` adds Eq. 7's
                ``alpha_t``; ``"none"`` disables scaling. See the class docstring
                for the derivation of all three.
            path:
                Probability path. Only ``"linear"`` is implemented.
            eps:
                Floor for the normalizer, guarding division by zero.

        Raises:
            ValueError: On an unknown ``weight_mode`` / ``path``, or an invalid
                time range, sample count, or chunk size.
        """
        super().__init__()
        if weight_mode not in WEIGHT_MODES:
            raise ValueError(f"weight_mode: expected one of {sorted(WEIGHT_MODES)}, got {weight_mode!r}")
        if path not in PATHS:
            raise ValueError(
                f"path: only {sorted(PATHS)} is implemented, got {path!r}. The path fixes alpha_t / sigma_t, "
                f"so it changes how x_t is built here AND how the caller converts a network output to "
                f"E[x_1|x_t] -- both must be updated together."
            )
        if not 0.0 <= t_min < t_max <= 1.0:
            raise ValueError(f"expected 0 <= t_min < t_max <= 1, got t_min={t_min}, t_max={t_max}")
        if num_t_samples < 1:
            raise ValueError(f"num_t_samples must be >= 1, got {num_t_samples}")
        if max_t_chunk_size == 0 or max_t_chunk_size < -1:
            raise ValueError(
                f"max_t_chunk_size must be -1 (no bound) or >= 1, got {max_t_chunk_size}. It counts DRAWS, "
                f"so the batch each denoiser sees is max_t_chunk_size * b rows."
            )

        self.t_min = float(t_min)
        self.t_max = float(t_max)
        self.num_t_samples = int(num_t_samples)
        self.max_t_chunk_size = int(max_t_chunk_size)
        self.weight_mode = weight_mode
        self.path = path
        self.eps = float(eps)

    def _sample_t(
        self,
        num: int,
        device: torch.device,
        generator: T.Optional[torch.Generator],
    ) -> torch.Tensor:
        """Draw ``num`` timesteps uniformly from ``[t_min, t_max]``.

        Args:
            num: How many to draw.
            device: Device for the result.
            generator: Optional RNG, for reproducibility in tests. NOT needed for
                DDP: ``t`` is a per-sample nuisance variable that does not change
                the graph, so ranks may legitimately draw different values.

        Returns:
            (num,) times in ``[t_min, t_max]``, fp32.
        """
        u = torch.rand(num, device=device, dtype=torch.float32, generator=generator)  # (num,)
        return u * (self.t_max - self.t_min) + self.t_min  # (num,)

    def _gradient_scale(
        self,
        mu_real: torch.Tensor,
        x1_data: torch.Tensor,
        t: torch.Tensor,
    ) -> T.Dict[str, torch.Tensor]:
        """Per-sample factor that MULTIPLIES ``(mu_fake - mu_real)``.

        Expressed as a multiplier rather than a divisor because the paper's combined
        form is ``alpha_t / mean|mu_real - x|`` -- one term above the line and one
        below -- so a divisor-only interface cannot express it.

        The L1 is against ``x1_data``, the CLEAN generator sample, per Eq. 8 and
        Appendix B. Using ``x_t`` here instead would be a quite different quantity
        at high noise, and would make the normalizer grow with the noise level
        rather than with the model disagreement.

        Args:
            mu_real: (n, nl, dl) reference denoised prediction, fp32.
            x1_data: (n, nl, dl) clean generator sample, detached, fp32.
            t: (n,) times, fp32. Equals ``alpha_t`` on the linear path.

        Returns:
            dict with:
                scale:
                    (n, 1, 1) strictly positive multiplier.
                normalizer:
                    (n, 1, 1) the ``mean|mu_real - x|`` term on its own, for
                    logging. 1 when ``weight_mode="none"``.
        """
        ones = torch.ones(x1_data.shape[0], 1, 1, device=x1_data.device, dtype=torch.float32)  # (n, 1, 1)
        if self.weight_mode == "none":
            return dict(scale=ones, normalizer=ones)

        # mean|mu_real - x| per sample == ||.||_1 / (nl * dl), i.e. Eq. 8's
        # CS / ||.||_1 with the CS folded into the mean.
        dims = tuple(range(1, mu_real.ndim))
        normalizer = (mu_real - x1_data).abs().mean(dim=dims, keepdim=True).clamp_min(self.eps)  # (n, 1, 1)
        scale = 1.0 / normalizer  # (n, 1, 1)

        if self.weight_mode == "dmd_paper":
            # Eq. 7's alpha_t, which on the linear path is t. Survives in the
            # NUMERATOR after the sigma_t^2 cancellation, so it attenuates at high
            # noise. Appendix B's implementation omits it.
            scale = scale * t.reshape(-1, *([1] * (mu_real.ndim - 1)))  # (n, 1, 1)

        return dict(scale=scale, normalizer=normalizer)

    def forward(
        self,
        x1: torch.Tensor,
        denoise_real: T.Callable[[torch.Tensor, torch.Tensor], torch.Tensor],
        denoise_fake: T.Callable[[torch.Tensor, torch.Tensor], torch.Tensor],
        generator: T.Optional[torch.Generator] = None,
    ) -> T.Dict[str, torch.Tensor]:
        """Estimate ``grad KL(q || p)`` and return it as a differentiable scalar.

        Args:
            x1:
                (b, nl, dl), a sample from the generator q, CARRYING GRADIENT.
                This is the only tensor the returned loss is differentiable in;
                everything else is treated as data.
            denoise_real:
                ``(x_t, t) -> E_p[x_1 | x_t]``, the REFERENCE model's denoised
                prediction. Called with ``x_t`` of shape ``(draws * b, nl, dl)`` and
                ``t`` of shape ``(draws * b,)``, where ``draws`` is
                ``num_t_samples`` bounded by ``max_t_chunk_size`` -- so it may be
                called several times per ``forward``, once per chunk. Called under
                ``no_grad``; free to run its network in bf16. For a
                velocity-predicting model, wrap it with ``x1_from_velocity``.
            denoise_fake:
                Same signature, for the model fitted to q's own samples.
            generator:
                Optional RNG for ``t`` and the corruption noise; see ``_sample_t``.

        Returns:
            dict with:
                loss:
                    (,), the surrogate. Its gradient w.r.t. ``x1`` is
                    ``grad / x1.numel()``. Add to an objective with a weight.
                grad_norm:
                    (,), detached mean ``|grad|`` BEFORE the ``1 / numel`` the
                    surrogate applies. The health metric to watch: it should be
                    near zero when q ~ p, and it is the number to compare against
                    the reconstruction gradient when tuning the KL weight.
                grad_x1_norm:
                    (,), detached ``||d loss / d x1||`` -- the surrogate's actual
                    gradient at ``x1``, i.e. ``||grad|| / x1.numel()``. Unlike
                    ``grad_norm`` this IS comparable to
                    ``torch.autograd.grad(other_loss, x1)[0].norm()`` for any other
                    loss sharing the same sample, which is what makes the KL weight
                    tunable rather than guessed.
                normalizer_mean:
                    (,), detached mean of ``mean|mu_real - x|``, the Eq. 8 term on
                    its own. A pixel-space heuristic in the paper, so on 8192 x d
                    latents it is worth watching for drift or for collapse toward
                    ``eps`` (which would blow the gradient up).
                t_mean:
                    (,), detached mean sampled time, as a sanity check on the range.
        """
        assert x1.ndim == 3, f"expected x1 of shape (b, nl, dl), got {tuple(x1.shape)}"

        # fp32 throughout; the denoisers re-enable autocast internally if they want it.
        with torch.autocast(device_type=x1.device.type, enabled=False):
            x1 = x1.float()  # (b, nl, dl)
            b, nl, dl = x1.shape
            k = self.num_t_samples
            n = k * b
            x1_det = x1.detach()  # (b, nl, dl)

            # ALL draws sampled up front, so the set of times used is the same whatever
            # `max_t_chunk_size` is -- only how many are evaluated per call changes.
            # `t` is (n,), i.e. kilobytes; it is the ACTIVATIONS behind the denoiser
            # calls that chunking exists to bound.
            t_all = self._sample_t(num=n, device=x1.device, generator=generator)  # (n,)

            # Draws per denoiser call. Clamped, so a chunk larger than k is not an error.
            step = k if self.max_t_chunk_size == -1 else min(self.max_t_chunk_size, k)

            # Accumulate the SUM over draws and divide once at the end. Equivalent to
            # `grad.reshape(k, b, ...).mean(dim=0)` on the whole batch -- and identical to
            # it when step == k, since `mean` is `sum / k`.
            grad_sum = torch.zeros((b, nl, dl), device=x1.device, dtype=torch.float32)  # (b, nl, dl)
            normalizer_sum = torch.zeros((), device=x1.device, dtype=torch.float32)  # (,)

            for i0 in range(0, k, step):
                kc = min(step, k - i0)  # draws in this chunk
                # Slice, not re-sample: rows [i0*b, (i0+kc)*b) are draws i0..i0+kc of
                # every sample, because `t_all` is laid out draw-major to match the
                # `repeat` below.
                t = t_all[i0 * b : (i0 + kc) * b]  # (kc*b,)

                # Repeat along dim 0 so index (i * b + j) is draw i of sample j, which is
                # what the reshape(kc, b, ...) below assumes. `Tensor.repeat` copies even
                # at (1, 1, 1), so the single-draw case -- the whole point of chunking --
                # skips it and aliases x1_det instead.
                x1_data = x1_det if kc == 1 else x1_det.repeat(kc, 1, 1)  # (kc*b, nl, dl)

                noise = torch.randn(
                    x1_data.shape,
                    device=x1.device,
                    dtype=torch.float32,
                    generator=generator,
                )  # (kc*b, nl, dl)

                # Linear path: x_t = (1 - t) * eps + t * x_1. Built from the DETACHED
                # sample -- the gradient reaches theta only through the surrogate, never
                # through this corruption.
                t_b = t.reshape(-1, 1, 1)  # (kc*b, 1, 1)
                x_t = (1.0 - t_b) * noise + t_b * x1_data  # (kc*b, nl, dl)

                with torch.no_grad():
                    mu_real = denoise_real(x_t, t).float()  # (kc*b, nl, dl)
                    mu_fake = denoise_fake(x_t, t).float()  # (kc*b, nl, dl)
                assert mu_real.shape == x_t.shape, (
                    f"denoise_real returned {tuple(mu_real.shape)}, want {tuple(x_t.shape)}"
                )
                assert mu_fake.shape == x_t.shape, (
                    f"denoise_fake returned {tuple(mu_fake.shape)}, want {tuple(x_t.shape)}"
                )
                # Both references must enter as DATA. The derivation differentiates
                # KL(q_theta || p) w.r.t. theta treating log p as a function of z alone -- if
                # p carried a gradient, minimizing the KL could move the REFERENCE instead of
                # the generator, which drives the objective to zero while learning nothing.
                # The `no_grad` above guarantees it; this asserts the postcondition, because a
                # denoiser that re-enabled grad internally, or this block being edited, would
                # otherwise fail silently.
                assert not mu_real.requires_grad and not mu_fake.requires_grad, (
                    f"a denoiser returned a graph-carrying prediction (real: {mu_real.requires_grad}, "
                    f"fake: {mu_fake.requires_grad}). Both must be plain data: the DMD gradient is "
                    f"delivered through x1 alone."
                )

                sdict = self._gradient_scale(mu_real=mu_real, x1_data=x1_data, t=t)

                # Descending this moves x1 toward mu_real -- see DIRECTION above.
                grad_c = (mu_fake - mu_real) * sdict["scale"]  # (kc*b, nl, dl)
                grad_sum += grad_c.reshape(kc, b, nl, dl).sum(dim=0)  # (b, nl, dl)
                normalizer_sum += sdict["normalizer"].sum()  # (,)

            grad = grad_sum / k  # (b, nl, dl) average over t draws

            # Gradient w.r.t. x1 is exactly grad / x1.numel(); see THE SURROGATE.
            loss = 0.5 * F.mse_loss(x1, (x1 - grad).detach(), reduction="mean")  # (,)

            return dict(
                loss=loss,  # (,)
                grad_norm=grad.abs().mean().detach(),  # (,)
                # What actually reaches the generator: the surrogate applies 1 / x1.numel()
                # (see THE SURROGATE), so `grad_norm` above -- the PRE-surrogate mean|grad| --
                # is off by that factor and cannot be compared against any other loss's
                # gradient. On an 8192 x 35 latent the factor is ~2.9e5, so the two differ by
                # five orders of magnitude. This one is the number to weigh a reward term's
                # `grad_x1_norm` against when setting the KL weight (beta).
                #
                # A NORM, where `grad_norm` is a mean absolute value: they are not on the same
                # scale even after the 1/numel, and that is deliberate -- this is meant to be
                # compared against `torch.autograd.grad(other_loss, x1)[0].norm()`, which is
                # the only quantity a caller can cheaply produce for a non-DMD loss.
                grad_x1_norm=(grad.norm() / x1.numel()).detach(),  # (,)
                # Accumulated across chunks, so this stays the mean over all n draws
                # rather than only the last chunk's.
                normalizer_mean=(normalizer_sum / n).detach(),  # (,)
                t_mean=t_all.mean().detach(),  # (,)
            )
