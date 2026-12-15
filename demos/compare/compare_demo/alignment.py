#
# For licensing see accompanying LICENSE file.
# Copyright (C) 2026 Apple Inc. All Rights Reserved.
#
"""Canonical conditioning camera, per-family alignment into LiTo's frame, and normalization.

Every method is conditioned on the image only. The conditioning camera below is bookkeeping: it is
where LiTo's training puts the input camera, and it is what the baselines' outputs are expressed
against. Its rotation is fixed (``R_c2b``); its radius / FoV only matter for the *fit* modes, which
place the object so its silhouette under this camera matches the input mask.

Alignment modes (``X_w = s R (X_local - c) + t``, ``c`` = robust bbox center of the gaussians with
opacity > 0.5):

    lito           none        identity (LiTo is generated in this frame)
                   fit         R = I, (s, t) fit to the input mask, starting from LiTo's own placement
    sam3d          none        R = CANONICAL_NONE_R (heading not input-aligned), s = 1, t = 0
                   pose_rot    R = SAM3D's predicted rotation mapped into the world, s = 1, t = 0
                   fit         predicted R, (s, t) fit to the input mask   (baselines.sam3d.align "fit")
    trellis        none        R = CANONICAL_NONE_R, s = 1, t = 0   (TRELLIS and MDT-dist)
                   search      coarse yaw/pitch search, (s, t) fit          (align_trellis "search")
                   search_fit  search + Adam refine of (R, s, t)            (align_trellis "search_fit")
"""

import contextlib
import dataclasses
import math
import time
import typing as T

import numpy as np

import torch

SH_C0 = 0.28209479177387814  # degree-0 SH basis constant; plain color = SH_C0 * sh + 0.5

FAMILY_LITO = "lito"
FAMILY_SAM3D = "sam3d"  # every SAM3D variant (see `slots.SAM3D_VARIANTS`)
FAMILY_MDT = "trellis"  # the TRELLIS pipeline: released TRELLIS or the MDT-dist student

#: Allowed alignment modes per family (see the module docstring).
ALIGN_MODES: T.Dict[str, T.Tuple[str, ...]] = {
    FAMILY_LITO: ("none", "fit"),
    FAMILY_SAM3D: ("none", "pose_rot", "fit"),
    FAMILY_MDT: ("none", "search", "search_fit"),
}
DEFAULT_ALIGN_MODE: T.Dict[str, str] = {
    FAMILY_LITO: "fit",  # every method is size / position fitted by default
    FAMILY_SAM3D: "fit",
    FAMILY_MDT: "search_fit",
}
NORMALIZE_MODES = ("none", "unit_extent")

#: No-fit rotation for both baselines: their local frames are z-up (TRELLIS canonical; SAM3D's
#: predicted pose maps local +z to world ~+z), placed as if the input camera were at TRELLIS's
#: yaw = pitch = 0, i.e. `align_trellis.canonical_to_world_rotation(canonical H_c2w, 0, 0)`:
#: (x, y, z) -> (y, -x, z). Not a y-up render basis: that lays objects on their side in this z-up
#: frame.
CANONICAL_NONE_R = torch.tensor([[0.0, 1.0, 0.0], [-1.0, 0.0, 0.0], [0.0, 0.0, 1.0]])

#: Opacity threshold for the alignment center (`baselines.sam3d.align`'s default).
ALIGN_OPACITY_THRESH = 0.5
#: Opacity threshold for normalization / pivot.
VIEW_OPACITY_THRESH = 0.9


# ============================================================================
# Conditioning camera
# ============================================================================


@dataclasses.dataclass
class CondCamera:
    """LiTo's canonical conditioning camera.

    Attributes:
        H_c2w: (4, 4), OpenCV camera-to-world; rotation is ``R_c2b``, pinhole at ``(radius, 0, 0)``.
        intrinsic: (3, 3), pixels at ``px`` x ``px``, principal point at the center.
        px: int, Image side the intrinsic is expressed at (the LiTo crop resolution).
        radius: float, Pinhole distance to the world origin.
        fov_h_deg: float, Horizontal field of view.
    """

    H_c2w: torch.Tensor
    intrinsic: torch.Tensor
    px: int
    radius: float
    fov_h_deg: float

    def to_json(self) -> T.Dict[str, T.Any]:
        return dict(
            H_c2w=self.H_c2w.tolist(),
            intrinsic=self.intrinsic.tolist(),
            px=self.px,
            radius=self.radius,
            fov_h_deg=self.fov_h_deg,
        )


def default_fov_h_deg(radius: float) -> float:
    """LiTo's render-time FoV rule, ``2 atan(1.25 / (r - 0.5))`` (`lito.trainers.multi.spec`)."""
    return math.degrees(2.0 * math.atan2(1.25, radius - 0.5))


def canonical_cond_camera(
    radius: float,
    fov_h_deg: T.Optional[float],
    px: int,
) -> CondCamera:
    """The canonical conditioning camera: z-up world, pinhole at ``(radius, 0, 0)`` looking at 0.

    Args:
        radius:
            float, Pinhole distance to the origin.
        fov_h_deg:
            float or None, Horizontal FoV; None uses `default_fov_h_deg`.
        px:
            int, Image side (square) the intrinsic is expressed at.

    Returns:
        CondCamera.
    """
    if fov_h_deg is None:
        fov_h_deg = default_fov_h_deg(radius)
    # R_c2b of LiTo's "z_up" conditioning frame (`lito.datasets.obj_wdset.convert_camera_wrt_cond_img_space`):
    # camera x (right) -> +y, camera y (down) -> -z, camera z (forward) -> -x. Written out so this module
    # needs no lito import.
    H_c2w = torch.eye(4)
    H_c2w[:3, :3] = torch.tensor([[0.0, 0.0, -1.0], [1.0, 0.0, 0.0], [0.0, -1.0, 0.0]])
    H_c2w[:3, 3] = torch.tensor([float(radius), 0.0, 0.0])
    focal = 0.5 * px / math.tan(math.radians(fov_h_deg) / 2.0)
    intrinsic = torch.tensor([[focal, 0.0, px / 2.0], [0.0, focal, px / 2.0], [0.0, 0.0, 1.0]])
    return CondCamera(H_c2w=H_c2w, intrinsic=intrinsic, px=int(px), radius=float(radius), fov_h_deg=float(fov_h_deg))


# ============================================================================
# Raw baseline outputs <-> device-independent local dicts
# ============================================================================


class LocalGaussian:
    """Duck-typed stand-in for a SAM3D / TRELLIS ``Gaussian`` built from a local dict.

    `baselines.sam3d.align.gaussian_to_local` (and everything in `align` / `align_trellis` built on it)
    only reads ``active_sh_degree`` and the ``get_*`` properties, so a raw output can be kept on the
    CPU as plain tensors and rebuilt on any device for re-alignment.
    """

    active_sh_degree = 0

    def __init__(self, local: T.Dict[str, torch.Tensor]):
        self._local = local

    @property
    def get_xyz(self) -> torch.Tensor:
        return self._local["xyz"]  # (n, 3)

    @property
    def get_scaling(self) -> torch.Tensor:
        return self._local["scaling"]  # (n, 3)

    @property
    def get_rotation(self) -> torch.Tensor:
        return self._local["quaternion"]  # (n, 4wxyz)

    @property
    def get_opacity(self) -> torch.Tensor:
        return self._local["opacity"]  # (n, 1)

    @property
    def get_features(self) -> torch.Tensor:
        return ((self._local["rgb"] - 0.5) / SH_C0).unsqueeze(1)  # (n, 1, 3rgb) SH DC


def raw_to_cpu(family: str, raw: T.Dict[str, T.Any]) -> T.Dict[str, T.Any]:
    """Reduce a baseline runner's output to CPU tensors: the local gaussians plus SAM3D's pose.

    Args:
        family:
            str, `FAMILY_SAM3D` or `FAMILY_MDT`.
        raw:
            dict, ``Sam3dRunner`` / ``MdtRunner`` output (``gaussian`` list, and for SAM3D
            ``rotation`` / ``translation`` / ``scale``).

    Returns:
        ``{"local": {xyz (n, 3), scaling (n, 3), quaternion (n, 4wxyz), opacity (n, 1), rgb (n, 3)},
        "rotation"?, "translation"?, "scale"?, "num_voxels"?}``, all on the CPU.
    """
    from baselines.sam3d import align

    local = align.gaussian_to_local(raw["gaussian"][0])
    if int(local["xyz"].shape[0]) == 0:
        raise RuntimeError(f"{family} produced an empty object (0 gaussians) — try more steps")
    out: T.Dict[str, T.Any] = {"local": {k: v.detach().float().cpu() for k, v in local.items()}}
    if family == FAMILY_SAM3D:
        for key in ("rotation", "translation", "scale"):
            out[key] = raw[key].detach().float().cpu()
    if raw.get("num_voxels") is not None:
        out["num_voxels"] = int(raw["num_voxels"])
    return out


def _raw_on_device(raw_cpu: T.Dict[str, T.Any], device: torch.device) -> T.Dict[str, T.Any]:
    """Inverse of `raw_to_cpu`: the runner-shaped dict `align` / `align_trellis` accept."""
    out: T.Dict[str, T.Any] = {
        "gaussian": [LocalGaussian({k: v.to(device) for k, v in raw_cpu["local"].items()})],
    }
    for key in ("rotation", "translation", "scale"):
        if key in raw_cpu:
            out[key] = raw_cpu[key].to(device)
    return out


# ============================================================================
# Alignment
# ============================================================================


def colors_to_sh(gs_dict: T.Dict[str, torch.Tensor]) -> T.Dict[str, torch.Tensor]:
    """`align.make_gs_dict` output (plain colors in ``rgb_sh``) -> SH-coefficient convention."""
    out = dict(gs_dict)
    out["rgb_sh"] = (gs_dict["rgb_sh"] - 0.5) / SH_C0  # (n, 1, 3rgb)
    return out


def _fixed_rotation_gs_dict(
    local: T.Dict[str, torch.Tensor],
    rot_tot: torch.Tensor,  # (3, 3)
) -> T.Dict[str, torch.Tensor]:
    """No-fit placement: rotate by ``rot_tot`` about the robust bbox center, unit scale, at 0."""
    from baselines.sam3d import align

    device = local["xyz"].device
    active = align._active_mask(local["opacity"], ALIGN_OPACITY_THRESH)  # (n,)
    center_local = align._bbox_center(local["xyz"][active])  # (3,)
    return align.make_gs_dict(
        local,
        rot_tot=rot_tot.to(device=device, dtype=torch.float32),
        scale_tot=torch.tensor(1.0, device=device),
        trans_tot=torch.zeros(3, device=device),
        center_local=center_local,
    )


def align_raw(
    family: str,
    raw_cpu: T.Dict[str, T.Any],
    mode: str,
    camera: CondCamera,
    cond_rgba: torch.Tensor,
    device: torch.device,
) -> T.Tuple[T.Dict[str, torch.Tensor], T.Dict[str, T.Any]]:
    """Place one baseline output in LiTo's frame with the given alignment mode.

    Args:
        family:
            str, `FAMILY_SAM3D` or `FAMILY_MDT`.
        raw_cpu:
            dict, `raw_to_cpu` output.
        mode:
            str, One of ``ALIGN_MODES[family]``.
        camera:
            CondCamera, The canonical conditioning camera; ``camera.px`` must match ``cond_rgba``.
        cond_rgba:
            (px, px, 4rgba) [0, 1], straight RGB. The LiTo-preprocessed crop: the fit target.
        device:
            torch.device, Where to run the alignment (the slot's GPU).

    Returns:
        ``(gs_dict, info)``: ``gs_dict`` in this package's convention (SH coefficients, degree 0) on
        ``device``; ``info`` is JSON-serializable (mode, timing, fit diagnostics).
    """
    assert mode in ALIGN_MODES[family], f"{family=} {mode=}"
    assert cond_rgba.shape[:2] == (camera.px, camera.px), f"{cond_rgba.shape=} {camera.px=}"
    t0 = time.time()
    H_c2w = camera.H_c2w.to(device)  # (4, 4)
    intrinsic = camera.intrinsic.to(device)  # (3, 3)
    alpha_cond = cond_rgba[..., 3].to(device)  # (px, px)
    rgb_cond = cond_rgba[..., :3].to(device)  # (px, px, 3) straight
    raw = _raw_on_device(raw_cpu, device)
    info: T.Dict[str, T.Any] = dict(align_mode=mode)

    with torch.cuda.device(device) if device.type == "cuda" else contextlib.nullcontext():
        if family == FAMILY_SAM3D:
            from baselines.sam3d import align

            if mode == "fit":
                gs_dict, fit_info = align.align_gaussians(raw, H_c2w, intrinsic, alpha_cond, mode="fit")
                info.update({k: v for k, v in fit_info.items() if k.startswith("fit_") or k == "scale"})
            else:
                local = raw["gaussian"][0]._local
                if mode == "pose_rot":
                    rot_l2c, _, _ = align.predicted_l2c(raw, device)  # (3, 3)
                    rot_tot = align.world_rotation(rot_l2c, H_c2w)  # (3, 3)
                else:
                    rot_tot = CANONICAL_NONE_R
                gs_dict = _fixed_rotation_gs_dict(local, rot_tot)
        elif family == FAMILY_MDT:
            if mode == "none":
                gs_dict = _fixed_rotation_gs_dict(raw["gaussian"][0]._local, CANONICAL_NONE_R)
            else:
                from baselines.mdt import align_trellis

                gs_dict, fit_info = align_trellis.align_gaussians_trellis(
                    raw, H_c2w, intrinsic, alpha_cond, rgb_cond, mode=mode
                )
                keep = ("yaw", "pitch", "scale", "search_score", "fit_score", "fit_iou")
                info.update({k: v for k, v in fit_info.items() if k in keep})
        else:
            raise ValueError(f"no alignment for family {family!r}")

    info["align_time"] = time.time() - t0
    return colors_to_sh(gs_dict), info


def fit_lito(
    gs_dict: T.Dict[str, torch.Tensor],
    camera: CondCamera,
    cond_rgba: torch.Tensor,
    device: torch.device,
) -> T.Tuple[T.Dict[str, torch.Tensor], T.Dict[str, T.Any]]:
    """LiTo ``fit`` mode: keep LiTo's orientation, fit uniform scale + translation to the input mask.

    The same silhouette fit (soft IoU + depth prior, `baselines.sam3d.align.fit_similarity_to_mask`) the
    baselines' fit modes use, so every fitted method is placed by one rule. It starts from LiTo's
    own placement (``s = 1``, center kept) rather than from the mask's bbox, since LiTo is already
    posed in this frame and only its size / distance are uncertain. No rotation is involved, so the
    degree-3 SH colors stay exact.

    Args:
        gs_dict:
            dict, LiTo's world-frame gaussians (this package's convention).
        camera:
            CondCamera, The canonical conditioning camera; ``camera.px`` must match ``cond_rgba``.
        cond_rgba:
            (px, px, 4rgba) [0, 1], The LiTo crop (only alpha is used).
        device:
            torch.device, Where to run the fit.

    Returns:
        ``(gs_dict, info)`` with ``X' = s (X - c) + t`` applied to positions and ``s`` to scales.
    """
    from baselines.sam3d import align

    assert cond_rgba.shape[:2] == (camera.px, camera.px), f"{cond_rgba.shape=} {camera.px=}"
    t0 = time.time()
    xyz = gs_dict["xyz_w"].to(device)  # (n, 3)
    local = dict(
        xyz=xyz,
        scaling=gs_dict["scaling"].to(device),  # (n, 3)
        quaternion=gs_dict["quaternion"].to(device),  # (n, 4wxyz)
        opacity=gs_dict["opacity"].to(device),  # (n, 1)
        rgb=torch.ones_like(xyz),  # (n, 3) unused: the fit renders alpha only
    )
    with torch.cuda.device(device) if device.type == "cuda" else contextlib.nullcontext():
        active = align._active_mask(local["opacity"], ALIGN_OPACITY_THRESH)  # (n,)
        center = align._bbox_center(xyz[active])  # (3,)
        fit = align.fit_similarity_to_mask(
            local,
            rot_tot=torch.eye(3, device=device),
            center_local=center,
            alpha_gt=cond_rgba[..., 3].to(device),
            H_c2w=camera.H_c2w.to(device),
            intrinsic=camera.intrinsic.to(device),
            init=(1.0, center),  # identity: X' = 1 * (X - c) + c
        )
    scale = float(fit["scale"])
    translation = fit["translation"].to(device=device, dtype=torch.float32)  # (3,)
    out = {k: v.to(device) for k, v in gs_dict.items()}
    out["xyz_w"] = scale * (xyz - center.reshape(1, 3)) + translation.reshape(1, 3)  # (n, 3)
    out["scaling"] = out["scaling"] * scale  # (n, 3)
    info = dict(
        align_mode="fit",
        scale=scale,
        translation=[float(x) for x in translation.tolist()],
        fit_iou=float(fit["iou"]),
        fit_iou_init=float(fit["iou_init"]),
        fit_steps=int(fit["steps"]),
        align_time=time.time() - t0,
    )
    return out, info


# ============================================================================
# Normalization and pivot
# ============================================================================


def view_center_extent(
    xyz: torch.Tensor,  # (n, 3)
    opacity: torch.Tensor,  # (n, 1)
) -> T.Tuple[torch.Tensor, float]:
    """Bbox center and largest side of the confident (opacity > 0.9) gaussians.

    Threshold first so a few faint floaters
    cannot dominate the box; fall back to all gaussians when none pass.

    Returns:
        ``(center (3,), extent)``.
    """
    active = opacity.reshape(-1) > VIEW_OPACITY_THRESH  # (n,)
    if not bool(active.any()):
        active = torch.ones_like(active)
    kept = xyz[active]  # (m, 3)
    lo, hi = kept.min(0).values, kept.max(0).values  # (3,), (3,)
    return (lo + hi) / 2.0, float((hi - lo).max().clamp_min(1e-6))


def normalize_gs_dict(
    gs_dict: T.Dict[str, torch.Tensor],
    mode: str,
) -> T.Tuple[T.Dict[str, torch.Tensor], T.Dict[str, T.Any]]:
    """Optionally center on the confident bbox and scale to unit largest extent.

    Keeps rotation (and so the input-view orientation); discards the alignment's size / position.

    Args:
        gs_dict:
            dict, This package's gaussian convention.
        mode:
            str, ``"none"`` (returned unchanged) or ``"unit_extent"``.

    Returns:
        ``(gs_dict, info)`` with ``info = {normalize, center, extent}``.
    """
    assert mode in NORMALIZE_MODES, f"{mode=}"
    if mode == "none":
        return gs_dict, dict(normalize=mode)
    center, extent = view_center_extent(gs_dict["xyz_w"], gs_dict["opacity"])
    out = dict(gs_dict)
    out["xyz_w"] = (gs_dict["xyz_w"] - center.reshape(1, 3)) / extent  # (n, 3)
    out["scaling"] = gs_dict["scaling"] / extent  # (n, 3)
    return out, dict(normalize=mode, center=center.tolist(), extent=extent)


ROTATION_CONVENTION = (
    "X_view = s R_user (X - pivot) + pivot + t, R_user = Rz(yaw) Ry(pitch) Rx(roll), degrees, LiTo world "
    "axes (three.js Euler order 'ZYX' in the viewer), s = manual_scale, t = manual_translation (world units)"
)


def user_rotation_matrix(yaw: float, pitch: float, roll: float) -> torch.Tensor:
    """Manual rotation ``R_user = Rz(yaw) Ry(pitch) Rx(roll)`` (degrees, about LiTo world axes).

    Matches the viewer's ``THREE.Euler(roll, pitch, yaw, 'ZYX')`` on the pivot group, which lives inside
    the z-up -> y-up group and so rotates in LiTo coordinates.

    Returns:
        (3, 3).
    """
    a, b, c = (math.radians(float(v)) for v in (yaw, pitch, roll))
    rz = torch.tensor([[math.cos(a), -math.sin(a), 0.0], [math.sin(a), math.cos(a), 0.0], [0.0, 0.0, 1.0]])
    ry = torch.tensor([[math.cos(b), 0.0, math.sin(b)], [0.0, 1.0, 0.0], [-math.sin(b), 0.0, math.cos(b)]])
    rx = torch.tensor([[1.0, 0.0, 0.0], [0.0, math.cos(c), -math.sin(c)], [0.0, math.sin(c), math.cos(c)]])
    return rz @ ry @ rx


def pivot_of(gs_dict: T.Dict[str, torch.Tensor]) -> T.List[float]:
    """Manual-rotation pivot: the confident bbox center, in world coordinates (3 floats)."""
    center, _ = view_center_extent(gs_dict["xyz_w"], gs_dict["opacity"])
    return [float(x) for x in center.tolist()]


# ============================================================================
# Saving
# ============================================================================


def to_plibs_gaussians(gs_dict: T.Dict[str, torch.Tensor]):
    """Wrap a gs_dict in `plibs.gs_utils.Gaussians` (for ``.spz`` / ``.ply``)."""
    from plibs import gs_utils

    n = int(gs_dict["xyz_w"].shape[0])
    rgb_sh = gs_dict["rgb_sh"].reshape(n, -1, 3).float()  # (n, (sh+1)^2, 3rgb)
    return gs_utils.Gaussians(
        sh_degree=int(round(np.sqrt(rgb_sh.shape[1]))) - 1,
        xyz_w=gs_dict["xyz_w"].reshape(n, 3).float(),  # (n, 3)
        rgb_sh=rgb_sh,
        rgb_sh_dc=None,
        rgb_sh_rest=None,
        scaling_logit=None,
        quaternion_prenorm=None,
        opacity_logit=None,
        scaling=gs_dict["scaling"].reshape(n, 3).float(),  # (n, 3) std, already activated
        quaternion=gs_dict["quaternion"].reshape(n, 4).float(),  # (n, 4wxyz)
        opacity=gs_dict["opacity"].reshape(n, 1).float(),  # (n, 1)
        min_scaling=0,  # already included by every family's decoder
        scaling_activation_type="none",
    )


def flatten_lito_gs_dict(gs_dict: T.Dict[str, torch.Tensor]) -> T.Dict[str, torch.Tensor]:
    """LiTo decoder output (arbitrary leading dims) -> this package's flat ``(n, ...)`` convention."""
    n = math.prod(gs_dict["xyz_w"].shape[:-1])
    return dict(
        xyz_w=gs_dict["xyz_w"].reshape(n, 3).float(),  # (n, 3)
        scaling=gs_dict["scaling"].reshape(n, 3).float(),  # (n, 3)
        quaternion=gs_dict["quaternion"].reshape(n, 4).float(),  # (n, 4wxyz)
        opacity=gs_dict["opacity"].reshape(n, 1).float(),  # (n, 1)
        rgb_sh=gs_dict["rgb_sh"].reshape(n, -1, 3).float(),  # (n, 16, 3rgb)
    )
