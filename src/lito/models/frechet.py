#
# For licensing see accompanying LICENSE file.
# Copyright (C) 2026 Apple Inc. All Rights Reserved.
#
# Differentiable Fréchet distance between two Gaussians.
#
# Used as a training-time loss against a fixed reference distribution (e.g.
# real-image features through a frozen extractor). Pairs with FeatureQueue
# (see lito.models.feature_queue) which produces the (μ, Σ) pair from a
# stream of generated-feature batches.

import logging
import typing as T

import torch

logger = logging.getLogger(__name__)


def precompute_sigma_ref_sqrt(sigma_ref: torch.Tensor) -> torch.Tensor:
    """Compute the symmetric square root of a reference covariance matrix.

    For PSD ``sigma_ref``, returns ``Σ^{1/2}`` such that
    ``Σ^{1/2} @ Σ^{1/2} == Σ``. Computed once via eigendecomposition and
    passed to ``compute_frechet_distance`` to enable the eigvalsh fast path.

    Disables autocast for the eigendecomposition + reconstruction matmul —
    eigh on bf16 inputs is unstable and the matmul output policy under
    autocast(bf16) would silently downcast.

    Args:
        sigma_ref:
            (d, d), PSD reference covariance.

    Returns:
        (d, d), symmetric square root.
    """
    with torch.autocast(device_type=sigma_ref.device.type, enabled=False):
        eigvals, eigvecs = torch.linalg.eigh(sigma_ref)  # (d,), (d, d)
        eigvals = torch.clamp(eigvals, min=0)
        return (eigvecs * eigvals.sqrt()) @ eigvecs.T  # (d, d)


def compute_frechet_distance(
    mu_ref: torch.Tensor,  # (d,)
    sigma_ref: torch.Tensor,  # (d, d)
    mu: torch.Tensor,  # (d,)
    sigma: torch.Tensor,  # (d, d)
    sigma_ref_sqrt: T.Optional[torch.Tensor] = None,  # (d, d)
    compute_with_symmetric_form: bool = True,
) -> torch.Tensor:
    """Differentiable Fréchet distance between two Gaussians.

    .. math::

        \\mathrm{FD}(P, Q) = \\|\\mu_P - \\mu_Q\\|^2
            + \\mathrm{tr}(\\Sigma_P) + \\mathrm{tr}(\\Sigma_Q)
            - 2\\,\\mathrm{tr}\\!\\left(\\sqrt{\\Sigma_P\\,\\Sigma_Q}\\right)

    Three implementations of the trace-of-matrix-square-root term, in
    preference order:

      - **precomputed-sqrt path**: caller passes ``sigma_ref_sqrt``. Reuse
        on every call — most efficient when Σ_ref is fixed across calls
        (classical FID against a frozen reference).
      - **on-the-fly symmetric form** (default when ``sigma_ref_sqrt`` is
        ``None``): compute Σ_ref^{1/2} via ``eigh``, then eigenvalues of
        the symmetric product ``Σ_ref^{1/2} Σ Σ_ref^{1/2}`` via
        ``eigvalsh``. Mathematically exact on PSD inputs (the similarity
        transform argument is in the elif-branch comment below);
        dispatches to cuSOLVER's symmetric solver — 5–20× faster than the
        non-symmetric fallback below at D ≈ 1024–2048 and never falls
        back to CPU LAPACK.
      - **non-symmetric fallback** (``compute_with_symmetric_form=False``):
        eigenvalues of the non-symmetric product ``Σ Σ_ref`` via
        ``torch.linalg.eigvals``. Has a CPU sync via ``.all()`` in the
        isfinite guard and may dispatch to CPU LAPACK on some PyTorch /
        cuSOLVER builds. Kept for completeness and as a numerical
        fallback if ``eigh`` fails to converge on a pathological Σ_ref;
        not recommended for training-time use.

    Disables autocast for the entire computation. Eigvals/eigvalsh on bf16
    inputs are numerically unstable, and the matmul under autocast(bf16)
    would silently demote even fp64 inputs on some PyTorch versions.

    Args:
        mu_ref: (d,), reference mean.
        sigma_ref: (d, d), reference covariance.
        mu: (d,), current mean (may carry gradient).
        sigma: (d, d), current covariance (may carry gradient).
        sigma_ref_sqrt:
            (d, d), optional. Symmetric square root of ``sigma_ref``,
            precomputed via ``precompute_sigma_ref_sqrt``. When provided,
            uses the precomputed-sqrt path.
        compute_with_symmetric_form:
            Only consulted when ``sigma_ref_sqrt is None``. When True
            (default), compute Σ_ref^{1/2} on the fly via ``eigh`` and use
            the symmetric eigvalsh path — preferred for training-time FD
            losses where Σ_ref changes every step. When False, fall back
            to the slower non-symmetric eigvals path. See the function
            description above for the math justifying the symmetric form.

    Returns:
        (), scalar Fréchet distance in the same dtype as ``sigma``.
    """
    with torch.autocast(device_type=sigma.device.type, enabled=False):
        # Coerce reference dtypes to match the current stats (e.g. ref stats may
        # be fp64 from numpy while current stats can also be fp64 — both sides
        # should agree before computing).
        compute_dtype = sigma.dtype
        mu_ref = mu_ref.to(dtype=compute_dtype)
        sigma_ref = sigma_ref.to(dtype=compute_dtype)

        # ---- Mean term: ||μ - μ_ref||² ----
        diff = mu - mu_ref  # (d,)
        mean_term = diff.dot(diff)  # ()

        # ---- Trace term: tr(Σ) + tr(Σ_ref) − 2·tr(sqrtm(Σ Σ_ref)) ----
        if sigma_ref_sqrt is not None:
            sigma_ref_sqrt = sigma_ref_sqrt.to(dtype=compute_dtype)  # (d, d)
            # The non-symmetric product Σ Σ_ref and the symmetric product
            # Σ_ref^{1/2} Σ Σ_ref^{1/2} share the same nonzero eigenvalues, but
            # eigvalsh on a symmetric matrix is exact and ~8× faster.
            m = sigma_ref_sqrt @ sigma @ sigma_ref_sqrt  # (d, d)
            m = 0.5 * (m + m.T)  # symmetrize against round-off
            evals = torch.linalg.eigvalsh(m)  # (d,)
            evals = torch.clamp(evals, min=0)
            tr_covmean = torch.sqrt(evals).sum()  # ()
        elif compute_with_symmetric_form:
            # On-the-fly symmetric form: compute Σ_ref^{1/2} via eigh per call,
            # then go through the symmetric eigvalsh path. Used for FD-style
            # training losses where Σ_ref changes every step (running EMA of
            # ref features), so precomputing Σ_ref^{1/2} once doesn't make
            # sense — but doing eigh per call is still much faster than the
            # non-symmetric eigvals path in the else branch below.
            #
            # Why this is mathematically correct (same FD value as the eigvals
            # branch, not an approximation):
            #   For PSD Σ_ref, the matrices Σ Σ_ref and
            #   Σ_ref^{1/2} Σ Σ_ref^{1/2} are *similar* — they share the same
            #   nonzero eigenvalues. To see it:
            #     Σ_ref^{1/2} Σ Σ_ref^{1/2}
            #       = Σ_ref^{1/2} (Σ Σ_ref) Σ_ref^{-1/2}
            #   which is a similarity transform of (Σ Σ_ref) by Σ_ref^{1/2}.
            #   Similar matrices have identical eigenvalues, so
            #     tr(sqrtm(Σ Σ_ref)) = Σᵢ √λᵢ(Σ_ref^{1/2} Σ Σ_ref^{1/2})
            #   which is exactly what eigvalsh + sqrt + sum below computes.
            #
            # Why this is faster on CUDA:
            #   - eigh / eigvalsh dispatch to cuSOLVER's *symmetric* solver
            #     (DSYEVD-class), heavily optimized — typically 5–20× faster
            #     than the general non-symmetric eigensolver (DGEES-class)
            #     used by eigvals at D ≈ 1024–2048.
            #   - On some PyTorch / cuSOLVER builds, eigvals on a non-symmetric
            #     CUDA tensor silently falls back to CPU LAPACK, adding a
            #     GPU→CPU sync plus serial LAPACK runtime to every FD call.
            #     eigh / eigvalsh have stable CUDA dispatch on every build
            #     we've seen.
            #   - Avoids the `if not torch.isfinite(product).all(): ...` guard
            #     in the else branch, which forces a per-call GPU→CPU sync via
            #     `.all()` in a Python `if` regardless of whether the warning
            #     fires.
            #
            # Net per-call cost: one eigh (≈ one eigvalsh) instead of one
            # eigvals plus one sync. Backward through eigh is supported by
            # autograd, and gradient still flows only through `sigma` since
            # `sigma_ref` is detached on the ref side of FDLoss.
            evals_ref, evecs_ref = torch.linalg.eigh(sigma_ref)  # (d,), (d, d)
            evals_ref = torch.clamp(evals_ref, min=0)
            sigma_ref_sqrt_local = (evecs_ref * evals_ref.sqrt()) @ evecs_ref.T  # (d, d)
            m = sigma_ref_sqrt_local @ sigma @ sigma_ref_sqrt_local  # (d, d)
            m = 0.5 * (m + m.T)  # symmetrize against round-off
            evals = torch.linalg.eigvalsh(m)  # (d,)
            evals = torch.clamp(evals, min=0)
            tr_covmean = torch.sqrt(evals).sum()  # ()
        else:
            # Non-symmetric fallback. Kept for completeness; not recommended for
            # training-time use (has a per-call CPU sync via .all() and may
            # dispatch to CPU LAPACK on some builds — see the elif comment
            # above). Useful only if `eigh` fails to converge on a pathological
            # Σ_ref, which we have not observed in practice.
            product = sigma @ sigma_ref  # (d, d)
            if not torch.isfinite(product).all():
                logger.warning("[compute_frechet_distance] non-finite product Σ Σ_ref — returning 1e6")
                return torch.tensor(1e6, device=sigma.device, dtype=compute_dtype)

            print("[warning] running eigvals (slow and dispatched to cpu)")
            eigvals = torch.linalg.eigvals(product).real  # (d,)
            eigvals = torch.clamp(eigvals, min=0)
            tr_covmean = torch.sqrt(eigvals).sum()  # ()

        trace_term = torch.diagonal(sigma).sum() + torch.diagonal(sigma_ref).sum() - 2.0 * tr_covmean  # ()
        return mean_term + trace_term  # () in compute_dtype
