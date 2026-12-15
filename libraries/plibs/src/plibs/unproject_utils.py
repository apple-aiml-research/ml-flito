#
# For licensing see accompanying LICENSE file.
# Copyright (C) 2026 Apple Inc. All Rights Reserved.
#
"""Unproject distorted pixels to camera-frame rays — the inverse of :func:`plibs.colmap_utils.distort_nic`.

``colmap_utils.distort_nic`` is the *forward* operator ``f: ideal_NIC -> distorted_NIC`` shared by every
COLMAP camera model. Ray-casting a **distorted** pixel is its inverse::

    u_px --(K^-1)--> distorted_NIC --(invert f)--> ideal_NIC --> ray = (u_nic, v_nic, 1)

(Note ``colmap_utils.compute_undistort_uv_map_*`` does *not* solve this: it pushes *pinhole* pixels
*forward* through ``distort_nic`` to build a resampling map, so it never inverts anything. Casting a ray
from a real, distorted pixel needs the true inverse, which — for the polynomial models — has no closed form
and is solved iteratively.)

Two solvers, same ``undistort_nic`` entry point:

``method="hybrid"`` (default) — dispatch on model family, using the cheapest robust solver for each:
    - Pinhole (``SIMPLE_PINHOLE`` / ``PINHOLE``): identity.
    - ``FOV``: closed form ``r = tan(r_d * omega) / (2 tan(omega / 2))``.
    - Radial-only perspective (``SIMPLE_RADIAL`` / ``RADIAL``): 1-D Newton in the radius ``r``
      (direction preserved), analytic derivative.
    - Radial-only fisheye (``SIMPLE_RADIAL_FISHEYE`` / ``RADIAL_FISHEYE`` / ``OPENCV_FISHEYE``):
      1-D Newton in the angle ``theta`` (best conditioned near a wide field of view), then ``r = tan(theta)``.
    - Tangential perspective (``OPENCV`` / ``FULL_OPENCV``) and tangential/thin-prism fisheye
      (``THIN_PRISM_FISHEYE`` / ``RAD_TAN_THIN_PRISM_FISHEYE``, a.k.a. Fisheye624): 2-D Newton on
      ``distort_nic`` (the map is not radially symmetric).

``method="newton2d"`` (Method A) — route *every* non-pinhole model through the same 2-D Newton on
    ``distort_nic``. This is exactly COLMAP's ``IterativeUndistortion`` (Newton with a central
    finite-difference Jacobian), reusing the single forward model for all coefficients. Kept as the
    uniform baseline the hybrid is measured against.

Conventions (identical to ``colmap_utils``):
    - Camera axes: OpenCV — ``+x`` right, ``+y`` down, ``+z`` forward.
    - NIC (normalized image coords): ``u_nic = X / Z``, ``v_nic = Y / Z``, unitless (NOT pixels). A ray
      ``alpha`` off-axis has ``sqrt(u_nic**2 + v_nic**2) = tan(alpha)``.
    - Returned ray is ``(u_nic, v_nic, 1)`` (on the ``z = 1`` plane); pass ``normalize=True`` for a unit
      direction (matches ``pycolmap``'s ``cam_ray_from_img``).

Backend / batching / autograd / precision:
    The math runs in torch (batched, broadcasting over a leading ``b``). Inputs may be ``np.ndarray``
    (converted, restored on exit) or ``torch.Tensor``. Both entry points **disable autocast** (on the
    inputs' device) and **TF32**, and upcast every input to **at least float32 before any arithmetic**, so a
    surrounding fp16 / bf16 autocast program cannot lower precision (e.g. quantize the ``K^-1`` division
    before the solve). The solve runs in the input's float dtype promoted to >= float32: **float32 by
    default** (accurate to ~5e-5 px — see ``bench_unproject.py``), or **float64** when you pass float64
    inputs on CPU/CUDA (MPS has no float64, so it always uses float32). Outputs are promoted to at least
    float32. ``undistort_nic`` is *not* autograd-tracked; for gradients use :func:`pixel_to_camera_ray` with
    ``differentiable=True``, which adds one implicit-function-theorem correction step (see that function's
    docstring for the math).
"""

import typing as T

import numpy as np

import torch

from plibs import linalg_utils
from plibs.colmap_utils import (
    _FISHEYE_MODELS,
    _PINHOLE_MODELS,
    CAMERA_MODEL_NAMES,
    _normalize_model_name,
    _pinhole_intrinsic_params,
    distort_nic,
    get_distortion_params,
)

# Model-family tables (canonical uppercase names, matching colmap_utils).
_RADIAL_ONLY_PERSP = ("SIMPLE_RADIAL", "RADIAL")  # direction-preserving; 1-D Newton in r
_RADIAL_ONLY_FISHEYE = ("SIMPLE_RADIAL_FISHEYE", "RADIAL_FISHEYE", "OPENCV_FISHEYE")  # 1-D Newton in theta
_TANGENTIAL_PERSP = ("OPENCV", "FULL_OPENCV")  # not radially symmetric; 2-D Newton
_TANGENTIAL_FISHEYE = ("THIN_PRISM_FISHEYE", "RAD_TAN_THIN_PRISM_FISHEYE")  # not radially symmetric; 2-D Newton

# Indices (into the distortion-only coeffs of get_distortion_params) of the *radial* coefficients per
# model — the c_i in  t_distorted = t * (1 + sum_i c_i * t**(2 i)).  Matches the layout distort_nic /
# _fisheye_thetad_radial use. For THIN_PRISM_FISHEYE / RAD_TAN_THIN_PRISM_FISHEYE these are the radial
# part only, used to seed the 2-D solve; the tangential/thin-prism terms are handled by the 2-D Newton.
_RADIAL_COEFF_IDX = {
    "SIMPLE_RADIAL": (0,),  # k
    "RADIAL": (0, 1),  # k1, k2
    "SIMPLE_RADIAL_FISHEYE": (0,),  # k
    "RADIAL_FISHEYE": (0, 1),  # k1, k2
    "OPENCV_FISHEYE": (0, 1, 2, 3),  # k1, k2, k3, k4
    "THIN_PRISM_FISHEYE": (0, 1, 4, 5),  # k1, k2, (skip p1, p2) k3, k4
    "RAD_TAN_THIN_PRISM_FISHEYE": (0, 1, 2, 3, 4, 5),  # k0..k5 (skip p0, p1, s0..s3)
}

# Newton defaults. Perspective 2-D needs few steps; the fisheye/1-D solves converge quadratically. The
# 2-D defaults mirror COLMAP's IterativeUndistortion (100 iters, ~1e-10 step tol, 1e-6 relative FD step).
_MAX_ITERS_1D = 50
_MAX_ITERS_2D = 100
_TOL = 1e-12  # convergence tolerance on the update / residual, in NIC units
_REL_STEP = 1e-6  # relative central-difference step for the 2-D Jacobian in float64 (matches COLMAP)
_REL_STEP_F32 = 1e-3  # ~ eps(float32) ** (1/3): the well-conditioned central-difference step in float32
_EPS = 1e-12  # small guard for divisions (radius -> 0, det -> 0)
_THETA_MAX = np.pi / 2.0 - 1e-7  # clamp fisheye angle strictly below 90 deg (tan blows up at 90)


def _as_torch(x: T.Union[np.ndarray, torch.Tensor], device, dtype) -> torch.Tensor:
    """Return ``x`` as a torch tensor on ``(device, dtype)`` (no copy when already matching)."""
    if isinstance(x, torch.Tensor):
        return x.to(device=device, dtype=dtype)
    return torch.as_tensor(np.asarray(x, dtype=np.float64), device=device, dtype=dtype)


def _compute_dtype(x: T.Union[np.ndarray, torch.Tensor]) -> torch.dtype:
    """Dtype to compute / return in: the input's float dtype promoted to at least float32.

    fp16 / bf16 -> float32, float32 -> float32, float64 -> float64, integer inputs -> float32. Handles both
    torch tensors and numpy arrays (numpy float64 stays float64, so the numpy path keeps full precision).
    This is the dtype the whole solve runs in — never reduced precision, so a surrounding fp16 / bf16
    autocast context cannot degrade the ``K^-1`` division, the Newton iterations, or the correction.
    """
    if isinstance(x, torch.Tensor):
        dt = x.dtype if x.is_floating_point() else torch.float32
    elif isinstance(x, np.ndarray) and np.issubdtype(x.dtype, np.floating):
        dt = torch.float64 if x.dtype == np.float64 else torch.float32  # np float32/float16 -> >= float32
    else:
        dt = torch.float32
    return torch.promote_types(dt, torch.float32)


def _device_type(x: T.Union[np.ndarray, torch.Tensor]) -> str:
    """Device type (``"cuda"`` / ``"cpu"`` / ``"mps"`` / ...) of ``x`` — the device to disable autocast on."""
    return x.device.type if isinstance(x, torch.Tensor) else "cpu"


def _eff_tol(tol: float, dtype: torch.dtype) -> float:
    """Convergence tol achievable in ``dtype`` — float32 cannot reach a ~1e-12 step, so floor near its eps."""
    return tol if dtype == torch.float64 else max(tol, float(torch.finfo(dtype).eps) * 4.0)


def _rel_step(dtype: torch.dtype) -> float:
    """Central-difference relative step: 1e-6 in float64 (COLMAP), ~eps**(1/3) in float32 (no cancellation)."""
    return _REL_STEP if dtype == torch.float64 else _REL_STEP_F32


def _cols(dp: torch.Tensor, indices: T.Sequence[int], ndim: int) -> T.List[torch.Tensor]:
    """Slice + reshape distortion coeffs for broadcasting over an ``(b, *)`` field.

    Args:
        dp: (b, k), distortion-only coeffs.
        indices: which columns of ``dp`` to take.
        ndim: ndim of the ``(b, *)`` field the coeffs broadcast against.

    Returns:
        list of (b, 1, ..., 1) tensors (one per index), with ``ndim - 1`` trailing singleton dims.
    """
    shape = (dp.shape[0],) + (1,) * (ndim - 1)
    return [dp[:, i].reshape(shape) for i in indices]


def _solve_radial_1d(
    coeffs: T.List[torch.Tensor],
    t_d: torch.Tensor,  # (b, *)
    max_iters: int,
    tol: float,
    clamp_max: T.Optional[float] = None,
) -> torch.Tensor:
    """Invert a direction-preserving radial map by 1-D Newton with an analytic derivative.

    Solves ``t`` from ``t_d = t * (1 + sum_i coeffs[i] * t**(2 (i + 1)))``, i.e. ``f(t) = t_d`` where
    ``f`` is the (monotone, near-origin) forward radial map. ``t`` is the perspective radius ``r`` or the
    fisheye angle ``theta``; ``t_d`` is the corresponding distorted quantity. Newton uses
    ``f'(t) = 1 + sum_i (2 (i + 1) + 1) coeffs[i] * t**(2 (i + 1))``.

    Args:
        coeffs: radial coeffs ``c_i``, each (b, 1, ..., 1), broadcastable over ``t_d``.
        t_d: (b, *), distorted radius / angle (>= 0).
        max_iters: Newton iteration cap.
        tol: stop when the max ``|step|`` over the batch drops below this.
        clamp_max: optional upper clamp on ``t`` each step (``theta`` < 90 deg for fisheye).

    Returns:
        (b, *), the solved ``t``.
    """
    t = t_d.clone()  # (b, *) — start at the distorted value (a good guess; distortion is a perturbation)
    eff_tol = _eff_tol(tol, t_d.dtype)  # float32 floors near its eps; float64 keeps the tight tol
    if clamp_max is not None:
        t = torch.clamp(t, min=0.0, max=clamp_max)
    for _ in range(max_iters):
        t2 = t * t  # (b, *)
        poly = torch.ones_like(t)  # 1 + sum_i c_i t^{2i}       (the forward radial factor)
        fprime = torch.ones_like(t)  # 1 + sum_i (2i+1) c_i t^{2i}  (d/dt of t * poly)
        power = t2  # t^{2}, then t^{4}, ...
        for i, c in enumerate(coeffs, start=1):
            poly = poly + c * power
            fprime = fprime + (2 * i + 1) * c * power
            power = power * t2
        step = (t_d - t * poly) / fprime  # Newton update
        t = t + step
        t = torch.clamp(t, min=0.0) if clamp_max is None else torch.clamp(t, min=0.0, max=clamp_max)
        if float(step.abs().max()) < eff_tol:
            break
    return t


def _newton_2d(
    model: str,
    dp: torch.Tensor,  # (b, k)
    u_nic_d: torch.Tensor,  # (b, *) target distorted NIC
    v_nic_d: torch.Tensor,  # (b, *)
    u_nic: torch.Tensor,  # (b, *) initial ideal NIC (updated in place across iterations)
    v_nic: torch.Tensor,  # (b, *)
    max_iters: int,
    tol: float,
) -> T.Tuple[torch.Tensor, torch.Tensor]:
    """Solve ``distort_nic(u_nic, v_nic) = (u_nic_d, v_nic_d)`` for the ideal NIC by damping-free Newton.

    Square 2x2 system, so the Newton step equals the Gauss-Newton step. The 2x2 Jacobian
    ``J = d distort_nic / d(u_nic, v_nic)`` is taken by **central finite differences** (relative step, dtype
    aware) and the linear solve uses the closed-form 2x2 inverse. This is COLMAP's ``IterativeUndistortion``
    algorithm, reusing ``distort_nic`` as the forward model for every coefficient set.

    Args:
        model: camera-model name (canonical uppercase).
        dp: (b, k), distortion-only coeffs.
        u_nic_d, v_nic_d: (b, *), the distorted NIC to invert.
        u_nic, v_nic: (b, *), initial guess for the ideal NIC.
        max_iters: iteration cap.
        tol: stop when the max residual ``|distort_nic(u_nic, v_nic) - (u_nic_d, v_nic_d)|`` drops below this
            (floored to what the working dtype can reach).

    Returns:
        ``(u_nic, v_nic)``, each (b, *).
    """
    eff_tol = _eff_tol(tol, u_nic.dtype)
    rel_step = _rel_step(u_nic.dtype)
    for _ in range(max_iters):
        du, dv = distort_nic(model, dp, u_nic, v_nic)  # forward at current estimate
        ru, rv = du - u_nic_d, dv - v_nic_d  # residual (b, *)
        if float(torch.maximum(ru.abs().max(), rv.abs().max())) < eff_tol:
            break
        # Central-difference columns of J = d(du, dv) / d(u_nic, v_nic). Step floored so near-axis points
        # (|u_nic| ~ 0) still get a finite perturbation.
        hu = torch.clamp(u_nic.abs() * rel_step, min=rel_step)  # (b, *)
        hv = torch.clamp(v_nic.abs() * rel_step, min=rel_step)
        du_pu, dv_pu = distort_nic(model, dp, u_nic + hu, v_nic)
        du_mu, dv_mu = distort_nic(model, dp, u_nic - hu, v_nic)
        du_pv, dv_pv = distort_nic(model, dp, u_nic, v_nic + hv)
        du_mv, dv_mv = distort_nic(model, dp, u_nic, v_nic - hv)
        j00 = (du_pu - du_mu) / (2.0 * hu)  # d du / d u_nic
        j10 = (dv_pu - dv_mu) / (2.0 * hu)  # d dv / d u_nic
        j01 = (du_pv - du_mv) / (2.0 * hv)  # d du / d v_nic
        j11 = (dv_pv - dv_mv) / (2.0 * hv)  # d dv / d v_nic
        det = j00 * j11 - j01 * j10
        det = torch.where(det.abs() < _EPS, torch.full_like(det, _EPS), det)
        step_u = (j11 * ru - j01 * rv) / det  # J^-1 @ residual
        step_v = (-j10 * ru + j00 * rv) / det
        u_nic = u_nic - step_u
        v_nic = v_nic - step_v
    return u_nic, v_nic


def _fisheye_guess(
    model: str,
    dp: torch.Tensor,  # (b, k)
    u_nic_d: torch.Tensor,  # (b, *) distorted NIC (== distorted theta-space coords for fisheye)
    v_nic_d: torch.Tensor,
    max_iters: int,
    tol: float,
) -> T.Tuple[torch.Tensor, torch.Tensor]:
    """Fisheye ideal-NIC guess from the radial-only inverse (ignores tangential/thin-prism).

    For fisheye models ``distort_nic`` maps ideal NIC -> **theta-space** distorted coords, so the distorted
    NIC radius is ``theta_d``. Solve ``theta`` from the radial polynomial, then the ideal NIC radius is
    ``tan(theta)`` in the same direction. Exact for the radial-only fisheye models; a strong seed for the
    THIN_PRISM_FISHEYE 2-D solve.

    Returns:
        ``(u_nic, v_nic)``, each (b, *).
    """
    theta_d = torch.sqrt(u_nic_d * u_nic_d + v_nic_d * v_nic_d)  # (b, *)
    coeffs = _cols(dp, _RADIAL_COEFF_IDX[_normalize_model_name(model)], u_nic_d.ndim)
    theta = _solve_radial_1d(coeffs, theta_d, max_iters, tol, clamp_max=_THETA_MAX)
    theta_d_safe = torch.where(theta_d > _EPS, theta_d, torch.ones_like(theta_d))
    scale = torch.where(theta_d > _EPS, torch.tan(theta) / theta_d_safe, torch.ones_like(theta_d))
    return u_nic_d * scale, v_nic_d * scale


def _undistort_nic_torch(
    model: str,
    dp: torch.Tensor,  # (b, k)
    u_nic_d: torch.Tensor,  # (b, *) distorted NIC
    v_nic_d: torch.Tensor,  # (b, *)
    method: str,
    max_iters_1d: int,
    max_iters_2d: int,
    tol: float,
) -> T.Tuple[torch.Tensor, torch.Tensor]:
    """Torch-only core: distorted NIC ``(u_nic_d, v_nic_d)`` -> ideal NIC ``(u_nic, v_nic)``. No grad.

    Computes in whatever dtype the inputs carry (the callers pick it — see :func:`_compute_dtype`).
    """
    model = _normalize_model_name(model)

    if model in _PINHOLE_MODELS:
        return u_nic_d.clone(), v_nic_d.clone()

    if method == "newton2d":  # Method A: everything through the 2-D Newton (== COLMAP IterativeUndistortion)
        if model in _FISHEYE_MODELS:  # seed with the fisheye-aware guess so wide FOV converges
            u_nic, v_nic = _fisheye_guess(model, dp, u_nic_d, v_nic_d, max_iters_1d, tol)
        else:
            u_nic, v_nic = u_nic_d.clone(), v_nic_d.clone()
        return _newton_2d(model, dp, u_nic_d, v_nic_d, u_nic, v_nic, max_iters_2d, tol)

    if method != "hybrid":
        raise ValueError(f"method must be 'hybrid' or 'newton2d', got '{method}'.")

    # ---- hybrid: dispatch on model family ----
    if model == "FOV":  # closed form
        omega = _cols(dp, (0,), u_nic_d.ndim)[0]  # (b, 1, ...)
        r_d = torch.sqrt(u_nic_d * u_nic_d + v_nic_d * v_nic_d)  # (b, *)
        t = 2.0 * torch.tan(omega / 2.0)  # (b, 1, ...)
        t_safe = torch.where(t.abs() > _EPS, t, torch.ones_like(t))
        r_d_safe = torch.where(r_d > _EPS, r_d, torch.ones_like(r_d))
        r = torch.tan(r_d * omega) / t_safe  # r = tan(r_d * omega) / t  (undo the FOV forward map)
        # scale = r / r_d, with the r_d -> 0 limit (omega / t) and the omega -> 0 identity.
        scale = torch.where(r_d > _EPS, r / r_d_safe, omega / t_safe)
        scale = torch.where(omega.abs() > _EPS, scale, torch.ones_like(scale))
        return u_nic_d * scale, v_nic_d * scale

    if model in _RADIAL_ONLY_PERSP:  # 1-D Newton in r; direction preserved
        r_d = torch.sqrt(u_nic_d * u_nic_d + v_nic_d * v_nic_d)  # (b, *)
        coeffs = _cols(dp, _RADIAL_COEFF_IDX[model], u_nic_d.ndim)
        r = _solve_radial_1d(coeffs, r_d, max_iters_1d, tol)
        r_d_safe = torch.where(r_d > _EPS, r_d, torch.ones_like(r_d))
        scale = torch.where(r_d > _EPS, r / r_d_safe, torch.ones_like(r_d))
        return u_nic_d * scale, v_nic_d * scale

    if model in _RADIAL_ONLY_FISHEYE:  # 1-D Newton in theta; direction preserved
        return _fisheye_guess(model, dp, u_nic_d, v_nic_d, max_iters_1d, tol)

    if model in _TANGENTIAL_PERSP:  # 2-D Newton from the distorted NIC
        return _newton_2d(model, dp, u_nic_d, v_nic_d, u_nic_d.clone(), v_nic_d.clone(), max_iters_2d, tol)

    if model in _TANGENTIAL_FISHEYE:  # 2-D Newton, seeded by the radial-only fisheye inverse
        u_nic, v_nic = _fisheye_guess(model, dp, u_nic_d, v_nic_d, max_iters_1d, tol)
        return _newton_2d(model, dp, u_nic_d, v_nic_d, u_nic, v_nic, max_iters_2d, tol)

    raise ValueError(f"Unknown COLMAP camera model '{model}'.")


def undistort_nic(
    model: str,
    distortion_params: T.Union[np.ndarray, torch.Tensor],  # (b, k)
    u_nic_distorted: T.Union[np.ndarray, torch.Tensor],  # (b, *)
    v_nic_distorted: T.Union[np.ndarray, torch.Tensor],  # (b, *)
    method: str = "hybrid",
    max_iters_1d: int = _MAX_ITERS_1D,
    max_iters_2d: int = _MAX_ITERS_2D,
    tol: float = _TOL,
) -> T.Tuple[T.Union[np.ndarray, torch.Tensor], T.Union[np.ndarray, torch.Tensor]]:
    """Invert :func:`plibs.colmap_utils.distort_nic`: distorted NIC -> ideal (pinhole) NIC, batched.

    Maps the *distorted* NIC a camera actually produces back to the *ideal* NIC ``(u_nic, v_nic)`` whose
    forward projection equals it. The ideal NIC is the outward viewing ray on the ``z = 1`` plane — the ray
    ``(u_nic, v_nic, 1)`` points from the camera center **into the scene** (+z forward), i.e. the pixel's
    line of sight, *not* the inward incoming-light direction. See :func:`pixel_to_camera_ray` to go from
    pixels to a 3-D ray. This is the exact inverse of ``distort_nic`` and shares its coefficient layout and
    batching contract.

    Args:
        model:
            camera-model name, case-insensitive (e.g. ``"OPENCV_FISHEYE"``).
        distortion_params:
            (b, k), distortion-only coeffs (``get_distortion_params`` output). A leading dim of ``1``
            broadcasts one coeff set over the batch.
        u_nic_distorted:
            (b, *), distorted NIC x — the inverse-intrinsics image of a pixel, ``(x_px - cx) / fx``.
            ``np.ndarray`` or ``torch.Tensor``, floating.
        v_nic_distorted:
            (b, *), distorted NIC y, ``(y_px - cy) / fy``; same backend / shape as ``u_nic_distorted``.
        method:
            ``"hybrid"`` (default; per-family solver) or ``"newton2d"`` (Method A; 2-D Newton on
            ``distort_nic`` for every model — COLMAP's algorithm).
        max_iters_1d:
            iteration cap for the 1-D radial / fisheye Newton and the fisheye seed.
        max_iters_2d:
            iteration cap for the 2-D Newton.
        tol:
            convergence tolerance on the Newton update / residual, in NIC units.

    Returns:
        ``(u_nic, v_nic)``, each (b, *), same backend as ``u_nic_distorted``, dtype promoted to at least
        float32 (fp16 / bf16 in -> float32 out; pass float64 inputs on CPU/CUDA to solve in float64 — MPS
        has no float64). Autocast (on the inputs' device) and TF32 are disabled internally, so a surrounding
        reduced-precision context cannot lower the result. Not autograd-tracked.

    Raises:
        ValueError: if ``model`` is unknown, ``method`` is invalid, or ``distortion_params`` is not 2-D.
    """
    model = _normalize_model_name(model)
    if model not in CAMERA_MODEL_NAMES:
        raise ValueError(f"Unknown COLMAP camera model '{model}'.")

    was_numpy = not (isinstance(u_nic_distorted, torch.Tensor) or isinstance(v_nic_distorted, torch.Tensor))
    ref = u_nic_distorted if isinstance(u_nic_distorted, torch.Tensor) else None
    device = ref.device if ref is not None else torch.device("cpu")
    compute_dtype = _compute_dtype(u_nic_distorted)  # >= float32; float64 only when float64 inputs are given

    # Disable autocast (for the inputs' device) + TF32 so a surrounding fp16 / bf16 autocast context or a
    # TF32 matmul mode cannot lower precision, and solve in >= float32. float32 is accurate to ~5e-5 px;
    # float64 only when the caller passes float64 inputs (and never on MPS, which has no float64).
    with linalg_utils.disable_tf32_and_autocast(device_type=_device_type(u_nic_distorted)):
        u_nic_d = _as_torch(u_nic_distorted, device, compute_dtype)
        v_nic_d = _as_torch(v_nic_distorted, device, compute_dtype)
        dp = _as_torch(distortion_params, device, compute_dtype)
        if dp.ndim != 2:
            raise ValueError(f"distortion_params must be (b, k), got shape {tuple(dp.shape)}.")
        with torch.no_grad():
            u_nic, v_nic = _undistort_nic_torch(model, dp, u_nic_d, v_nic_d, method, max_iters_1d, max_iters_2d, tol)

    if was_numpy:
        return u_nic.cpu().numpy(), v_nic.cpu().numpy()
    return u_nic.to(dtype=compute_dtype), v_nic.to(dtype=compute_dtype)


def _fd_jacobian_detached(
    model: str,
    dp: torch.Tensor,  # (b, k)
    u_nic: torch.Tensor,  # (b, *)
    v_nic: torch.Tensor,
) -> T.Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Central finite-difference 2x2 Jacobian ``J = d distort_nic / d(u_nic, v_nic)`` at the point, detached.

    Returns ``(j00, j01, j10, j11)`` (each (b, *)) — the entries of ``[[du/du, du/dv], [dv/du, dv/dv]]``.
    """
    rel_step = _rel_step(u_nic.dtype)
    with torch.no_grad():
        hu = torch.clamp(u_nic.abs() * rel_step, min=rel_step)
        hv = torch.clamp(v_nic.abs() * rel_step, min=rel_step)
        du_pu, dv_pu = distort_nic(model, dp, u_nic + hu, v_nic)
        du_mu, dv_mu = distort_nic(model, dp, u_nic - hu, v_nic)
        du_pv, dv_pv = distort_nic(model, dp, u_nic, v_nic + hv)
        du_mv, dv_mv = distort_nic(model, dp, u_nic, v_nic - hv)
        j00 = (du_pu - du_mu) / (2.0 * hu)
        j10 = (dv_pu - dv_mu) / (2.0 * hu)
        j01 = (du_pv - du_mv) / (2.0 * hv)
        j11 = (dv_pv - dv_mv) / (2.0 * hv)
    return j00, j01, j10, j11


def _undistort_nic_ift(
    model: str,
    dp: torch.Tensor,  # (b, k) — may require grad
    u_nic_d: torch.Tensor,  # (b, *) distorted NIC — may require grad
    v_nic_d: torch.Tensor,
    max_iters_1d: int,
    max_iters_2d: int,
    tol: float,
    method: str,
) -> T.Tuple[torch.Tensor, torch.Tensor]:
    """Differentiable ideal NIC via the implicit function theorem (one correction step).

    Let ``F(x, y, p) = distort_nic(x, p) - y = 0`` define the ideal NIC ``x*(y, p)`` implicitly (``y`` the
    distorted NIC, ``p`` the distortion coeffs, ``J = d distort_nic / d x``). The IFT gives::

        dx*/dy = J^-1                 dx*/dp = -J^-1 (d distort_nic / dp)

    We first solve for ``x*`` with grad disabled, then take a single Newton correction with ``J`` and
    ``x*`` **detached** and grad flowing only through the residual ``distort_nic(x*, p) - y``::

        x = x*  -  J^-1 (distort_nic(x*, p) - y)

    Because ``d(residual)/dy = -I`` and ``d(residual)/dp = d distort_nic/dp``, this one step reproduces
    the IFT derivatives exactly, while its value stays ~``x*`` (the residual is ~0 at convergence). Cost:
    O(1) extra forward evals, O(1) memory — no unrolling of the solver.

    Returns:
        ``(u_nic, v_nic)``, each (b, *), autograd-connected to ``u_nic_d`` / ``v_nic_d`` / ``dp``.
    """
    # 1) Solve detached for an accurate x* (in the working dtype — >= float32; float64 if given so on CPU/CUDA).
    with torch.no_grad():
        u_nic_star, v_nic_star = _undistort_nic_torch(
            model,
            dp.detach(),
            u_nic_d.detach(),
            v_nic_d.detach(),
            method,
            max_iters_1d,
            max_iters_2d,
            tol,
        )
    u_nic_star = u_nic_star.detach()
    v_nic_star = v_nic_star.detach()

    if _normalize_model_name(model) in _PINHOLE_MODELS:
        # Identity map: x = y exactly, derivative I. Keep the autograd link to the distorted NIC.
        return u_nic_d, v_nic_d

    # 2) Detached J at x*.
    j00, j01, j10, j11 = _fd_jacobian_detached(model, dp.detach(), u_nic_star, v_nic_star)
    det = j00 * j11 - j01 * j10
    det = torch.where(det.abs() < _EPS, torch.full_like(det, _EPS), det)

    # 3) One differentiable Newton correction (grad flows via distort_nic(x*, p) and the distorted NIC only).
    du, dv = distort_nic(model, dp, u_nic_star, v_nic_star)  # x* detached -> grad w.r.t. p only
    ru, rv = du - u_nic_d, dv - v_nic_d  # residual carries d/d(distorted NIC) = -I
    step_u = (j11 * ru - j01 * rv) / det
    step_v = (-j10 * ru + j00 * rv) / det
    return u_nic_star - step_u, v_nic_star - step_v


def _reshape_intrinsic(v: T.Union[float, np.ndarray, torch.Tensor], device, dtype, ndim: int) -> torch.Tensor:
    """Scalar or ``(b,)`` intrinsic -> ``(b, 1, ..., 1)`` torch tensor broadcastable over an ``(b, *)`` field."""
    t = _as_torch(v, device, dtype) if not isinstance(v, torch.Tensor) else v.to(device=device, dtype=dtype)
    return t.reshape((-1,) + (1,) * (ndim - 1))


def pixel_to_camera_ray(
    model: str,
    fx: T.Union[float, np.ndarray, torch.Tensor],  # scalar or (b,)
    fy: T.Union[float, np.ndarray, torch.Tensor],
    cx: T.Union[float, np.ndarray, torch.Tensor],
    cy: T.Union[float, np.ndarray, torch.Tensor],
    distortion_params: T.Optional[T.Union[np.ndarray, torch.Tensor]],  # (b, k) | (k,) | None
    u_px: T.Union[np.ndarray, torch.Tensor],  # (b, *)
    v_px: T.Union[np.ndarray, torch.Tensor],  # (b, *)
    normalize: bool = False,
    differentiable: bool = False,
    method: str = "hybrid",
    max_iters_1d: int = _MAX_ITERS_1D,
    max_iters_2d: int = _MAX_ITERS_2D,
    tol: float = _TOL,
) -> T.Union[np.ndarray, torch.Tensor]:
    """Cast a camera-frame ray from a distorted pixel: ``u_px -> K^-1 -> undistort -> (u_nic, v_nic, 1)``.

    Args:
        model: camera-model name, case-insensitive.
        fx, fy, cx, cy: pinhole intrinsics in pixels, each scalar or (b,).
        distortion_params: (b, k) (or (k,) / ``None`` for pinhole) distortion-only coeffs.
        u_px: (b, *), pixel column (x) coords (origin top-left, centers at ``*.5``).
        v_px: (b, *), pixel row (y) coords; same backend / shape as ``u_px``.
        normalize: if True, return unit rays (matches ``pycolmap.Camera.cam_ray_from_img``); else the
            ``z = 1`` form ``(u_nic, v_nic, 1)``.
        differentiable: if True, the ray is autograd-connected to the pixel coords and
            ``distortion_params`` via one implicit-function-theorem correction (see :func:`_undistort_nic_ift`).
            If False (default), the result is detached (a fast preprocessing solve).
        method: ``"hybrid"`` (default) or ``"newton2d"`` (Method A).
        max_iters_1d, max_iters_2d, tol: solver controls (see :func:`undistort_nic`).

    Returns:
        (b, *, 3), the camera-frame ray, same backend as ``u_px``, dtype promoted to at least float32
        (fp16 / bf16 in -> float32 out; pass float64 inputs on CPU/CUDA to solve in float64 — MPS has no
        float64). Autocast (on the inputs' device) and TF32 are disabled internally and inputs are upcast to
        >= float32 before any arithmetic, so a surrounding reduced-precision context cannot degrade the
        result. OpenCV axes (+x right, +y down, +z forward). The direction points **outward from the camera
        center into the scene** (+z forward) — the pixel's line of sight, *not* the inward incoming-light
        direction.

    Raises:
        ValueError: if ``model`` / ``method`` is invalid.
    """
    model = _normalize_model_name(model)
    if model not in CAMERA_MODEL_NAMES:
        raise ValueError(f"Unknown COLMAP camera model '{model}'.")

    was_numpy = not (isinstance(u_px, torch.Tensor) or isinstance(v_px, torch.Tensor))
    ref = u_px if isinstance(u_px, torch.Tensor) else None
    device = ref.device if ref is not None else torch.device("cpu")
    compute_dtype = _compute_dtype(u_px)  # >= float32; K^-1, solve and correction never run in fp16 / bf16

    # Disable autocast (for the inputs' device) + TF32, and upcast every input to >= float32 *before* any
    # arithmetic, so a surrounding fp16 / bf16 autocast program cannot quantize the K^-1 division
    # (u_px - cx) / fx before the solve. float32 is accurate to ~5e-5 px; pass float64 inputs on CPU/CUDA
    # for a float64 solve (MPS has no float64).
    with linalg_utils.disable_tf32_and_autocast(device_type=_device_type(u_px)):
        u_px_t = _as_torch(u_px, device, compute_dtype)  # (b, *)
        v_px_t = _as_torch(v_px, device, compute_dtype)
        ndim = u_px_t.ndim
        fx_t = _reshape_intrinsic(fx, device, compute_dtype, ndim)  # (b, 1, ...)
        fy_t = _reshape_intrinsic(fy, device, compute_dtype, ndim)
        cx_t = _reshape_intrinsic(cx, device, compute_dtype, ndim)
        cy_t = _reshape_intrinsic(cy, device, compute_dtype, ndim)

        if distortion_params is None:
            dp = torch.zeros((1, 0), device=device, dtype=compute_dtype)
        else:
            dp = (
                distortion_params
                if isinstance(distortion_params, torch.Tensor)
                else _as_torch(distortion_params, device, compute_dtype)
            )
            dp = torch.atleast_2d(dp.to(device=device, dtype=compute_dtype))  # (b, k)

        # K^-1: pixel -> distorted NIC (in the compute dtype, >= float32).
        u_nic_d = (u_px_t - cx_t) / fx_t  # (b, *)
        v_nic_d = (v_px_t - cy_t) / fy_t

        if differentiable:
            u_nic, v_nic = _undistort_nic_ift(model, dp, u_nic_d, v_nic_d, max_iters_1d, max_iters_2d, tol, method)
        else:
            with torch.no_grad():
                u_nic, v_nic = _undistort_nic_torch(
                    model, dp, u_nic_d, v_nic_d, method, max_iters_1d, max_iters_2d, tol
                )

        ray = torch.stack([u_nic, v_nic, torch.ones_like(u_nic)], dim=-1)  # (b, *, 3)
        if normalize:
            ray = torch.nn.functional.normalize(ray, dim=-1)

    if was_numpy:
        return ray.detach().cpu().numpy()
    return ray


def unproject_colmap(
    camera_colmap,  # plibs.colmap_utils.Camera
    uv_px: T.Union[np.ndarray, torch.Tensor],  # (n, 2) | (*, 2)
    normalize: bool = False,
    differentiable: bool = False,
    method: str = "hybrid",
) -> T.Union[np.ndarray, torch.Tensor]:
    """Cast camera-frame rays for pixels of a raw COLMAP :class:`~plibs.colmap_utils.Camera`.

    Thin wrapper over :func:`pixel_to_camera_ray` that pulls ``(fx, fy, cx, cy)`` and the distortion coeffs
    off the COLMAP camera. Mirrors :func:`plibs.colmap_utils.undistort_to_pinhole_colmap`.

    Args:
        camera_colmap: the raw COLMAP camera (intrinsics + model + distortion).
        uv_px: (*, 2), pixel coords ``(u_px, v_px)`` (origin top-left, centers at ``*.5``).
        normalize: unit rays if True, else the ``z = 1`` form.
        differentiable: autograd-connect the rays to ``uv_px`` (see :func:`pixel_to_camera_ray`).
        method: ``"hybrid"`` (default) or ``"newton2d"``.

    Returns:
        (*, 3), camera-frame rays, same backend as ``uv_px``. The direction points **outward from the
        camera center into the scene** (+z forward) — the pixel's line of sight, *not* the inward
        incoming-light direction.
    """
    fx, fy, cx, cy = _pinhole_intrinsic_params(camera_colmap)
    dp = get_distortion_params(camera_colmap.model, camera_colmap.params)  # (k,)

    is_torch = isinstance(uv_px, torch.Tensor)
    u_px = uv_px[..., 0]  # (*,)
    v_px = uv_px[..., 1]
    dp_batched = (torch.as_tensor(dp)[None] if is_torch else np.asarray(dp)[None]) if dp.size else None

    ray = pixel_to_camera_ray(
        camera_colmap.model,
        fx,
        fy,
        cx,
        cy,
        dp_batched,
        u_px[None],  # (1, *)
        v_px[None],
        normalize=normalize,
        differentiable=differentiable,
        method=method,
    )
    return ray[0]  # (*, 3)
