#
# For licensing see accompanying LICENSE file.
# Copyright (C) 2026 Apple Inc. All Rights Reserved.
#
"""Put SAM 3D Objects' gaussians into LiTo's world frame.

SAM3D emits gaussians in an object-local frame plus a predicted local->camera pose
``(quaternion, translation, scale)``. LiTo's world frame is camera-anchored: z up, the conditioning
camera on the +x axis looking at the origin, and the object roughly centered on the origin (see
`compare_demo.alignment.canonical_cond_camera`).

Coordinate chain (column-vector convention throughout)
------------------------------------------------------
``sam3d_objects`` composes its pose with pytorch3d's *row-vector* ``Transform3d``:

    ``compose_transform(s, R, t).transform_points(p) == (p * s) @ R + t``

so with ``R = quaternion_to_matrix(q_l2c)`` the effective column-vector map is

    ``X_p3dcam = s * R.T @ X_local + t``                                          (1)

(the same reason ``notebook/inference.py::make_scene`` left-multiplies the per-gaussian
quaternion by ``quaternion_invert(q_l2c)`` rather than by ``q_l2c``).

That camera frame is pytorch3d's (+x left, +y up, +z forward); SAM3D converts it to the
OpenCV frame used by every rasterizer here by flipping x and y (see
``layout_post_optimization_utils.flip_coords_pytorch3d_to_opencv``):

    ``X_cvcam = F @ X_p3dcam``,  ``F = diag(-1, -1, +1)``                         (2)

and LiTo's cameras are OpenCV ``H_c2w`` (``plibs.structures.Camera``: +x right, +y down,
+z forward), so

    ``X_world = R_c2w @ X_cvcam + t_c2w``                                         (3)

Composing (1)-(3) gives a similarity transform ``X_world = s * R_tot @ X_local + t_tot``
with ``R_tot = R_c2w @ F @ R.T`` (a proper rotation: ``det F = +1``).

Alignment modes
---------------
Only the rotation part of SAM3D's pose is scene-scale invariant. Its translation and
scale are expressed in a pointmap-derived "scene" gauge (see
``sam3d_objects.data.dataset.tdfy.pose_target``) that has no counterpart in LiTo's
object-centric frame. `align_gaussians` therefore supports:

``fit`` (default)
    Keep SAM3D's predicted orientation; solve the remaining 4 DOF (uniform scale +
    translation) so the rendered silhouette matches the *conditioning view's* alpha --
    i.e. only from the image the model was given.
``pose``
    Use SAM3D's predicted pose verbatim.
``pose_fit``
    Initialize from the predicted pose, then run the same silhouette fit.
"""

import typing as T

import numpy as np

import torch

from plibs import gs_utils, linalg_utils

# Spherical-harmonics DC factor used by 3DGS (and therefore by SAM3D's Gaussian).
SH_C0 = 0.28209479177387814


# pytorch3d camera frame -> OpenCV camera frame (and its own inverse).
P3D_TO_OPENCV = torch.tensor([[-1.0, 0.0, 0.0], [0.0, -1.0, 0.0], [0.0, 0.0, 1.0]])


ALIGN_MODES = ("fit", "pose", "pose_fit")


def gaussian_to_local(gs) -> T.Dict[str, torch.Tensor]:
    """Read a ``sam3d_objects`` ``Gaussian`` into plain tensors in its local frame.

    Args:
        gs: a ``sam3d_objects.model.backbone.tdfy_dit.representations.gaussian.Gaussian``.

    Returns:
        ``{xyz (n, 3), scaling (n, 3), quaternion (n, 4wxyz), opacity (n, 1),
        rgb (n, 3rgb)}``. ``rgb`` is the evaluated degree-0 SH, i.e. plain colors in
        [0, 1] — which is what ``plibs.gs_utils.render_3dgs_gsplat`` wants when
        ``sh_degree == 0`` (it forwards them to gsplat as raw colors).
    """
    sh_degree = int(getattr(gs, "active_sh_degree", 0))
    if sh_degree != 0:
        raise NotImplementedError(
            f"SAM3D gaussians with sh_degree={sh_degree} are not supported; rotating "
            "view-dependent SH into the world frame is not implemented."
        )
    features = gs.get_features.float()  # (n, 1, 3rgb) degree-0 SH coefficients
    assert features.ndim == 3 and features.shape[1] == 1 and features.shape[2] == 3, f"{features.shape=}"
    return dict(
        xyz=gs.get_xyz.float(),  # (n, 3)
        scaling=gs.get_scaling.float(),  # (n, 3) std, already includes mininum_kernel_size
        quaternion=gs.get_rotation.float(),  # (n, 4wxyz) R_g2local
        opacity=gs.get_opacity.float(),  # (n, 1)
        rgb=(SH_C0 * features[:, 0, :] + 0.5).clamp_min(0.0),  # (n, 3rgb)
    )


def predicted_l2c(out: T.Dict[str, T.Any], device: torch.device) -> T.Tuple[torch.Tensor, float, torch.Tensor]:
    """SAM3D's predicted local->pytorch3d-camera similarity, as ``(R (3, 3), s, t (3,))``.

    ``R`` is returned already transposed into the column-vector convention (eq. (1) in
    the module docstring), so ``X_p3dcam = s * R @ X_local + t``.
    """
    from pytorch3d.transforms import quaternion_to_matrix

    for key in ("rotation", "translation", "scale"):
        if key not in out:
            raise RuntimeError(
                f"the SAM3D pipeline returned no {key!r}: its pose decoder is disabled "
                "('default'). A pose-predicting checkpoint is required to place the "
                "object relative to the conditioning camera."
            )
    quat = out["rotation"].reshape(-1, 4)[0].to(device=device, dtype=torch.float32)  # (4wxyz)
    rot = quaternion_to_matrix(quat).t().contiguous()  # (3, 3) column-convention R.T
    scale = out["scale"].reshape(-1)[:3].to(device=device, dtype=torch.float32)  # (3,)
    if not torch.allclose(scale, scale[:1].expand(3), rtol=1e-3, atol=1e-5):
        print(f"[sam3d] non-uniform predicted scale {scale.tolist()}; using its mean")
    translation = out["translation"].reshape(-1, 3)[0].to(device=device, dtype=torch.float32)  # (3,)
    return rot, float(scale.mean().item()), translation


def world_rotation(rot_l2c: torch.Tensor, H_c2w: torch.Tensor) -> torch.Tensor:
    """``R_tot = R_c2w @ F @ R_l2c`` — the local->world rotation. Shapes: (3, 3), (4, 4) -> (3, 3)."""
    flip = P3D_TO_OPENCV.to(device=rot_l2c.device, dtype=rot_l2c.dtype)  # (3, 3)
    return H_c2w[:3, :3].to(rot_l2c.dtype) @ flip @ rot_l2c


def world_translation(translation_l2c: torch.Tensor, H_c2w: torch.Tensor) -> torch.Tensor:
    """``t_tot = R_c2w @ F @ t_l2c + t_c2w``. Shapes: (3,), (4, 4) -> (3,)."""
    flip = P3D_TO_OPENCV.to(device=translation_l2c.device, dtype=translation_l2c.dtype)  # (3, 3)
    H_c2w = H_c2w.to(translation_l2c.dtype)
    return H_c2w[:3, :3] @ (flip @ translation_l2c) + H_c2w[:3, 3]


def make_gs_dict(
    local: T.Dict[str, torch.Tensor],
    rot_tot: torch.Tensor,  # (3, 3)
    scale_tot: torch.Tensor,  # () or (1,)
    trans_tot: torch.Tensor,  # (3,)
    center_local: T.Optional[torch.Tensor] = None,  # (3,)
    rgb_override: T.Optional[torch.Tensor] = None,  # (n, 3)
) -> T.Dict[str, torch.Tensor]:
    """Apply ``X_w = s * R @ (X_local - c) + t`` to a local gaussian dict.

    Returns the ``gs_dict`` layout ``lito.trainers.lito_trainer.render_gaussians`` /
    `render_gs_dict` consume: ``{xyz_w (n, 3), scaling (n, 3), quaternion (n, 4wxyz),
    opacity (n, 1), rgb_sh (n, 1, 3rgb)}``.
    """
    from pytorch3d.transforms import matrix_to_quaternion, quaternion_multiply

    xyz = local["xyz"]  # (n, 3)
    if center_local is not None:
        xyz = xyz - center_local.reshape(1, 3)
    scale_tot = scale_tot.reshape(())
    xyz_w = scale_tot * (xyz @ rot_tot.t()) + trans_tot.reshape(1, 3)  # (n, 3)
    quat_tot = matrix_to_quaternion(rot_tot.unsqueeze(0))  # (1, 4wxyz)
    quaternion = quaternion_multiply(quat_tot.expand_as(local["quaternion"]), local["quaternion"])  # (n, 4)
    rgb = local["rgb"] if rgb_override is None else rgb_override
    return dict(
        xyz_w=xyz_w,  # (n, 3)
        scaling=local["scaling"] * scale_tot,  # (n, 3)
        quaternion=quaternion,  # (n, 4wxyz)
        opacity=local["opacity"],  # (n, 1)
        rgb_sh=rgb.unsqueeze(-2),  # (n, 1, 3rgb)
    )


@linalg_utils.disable_tf32_and_autocast()
def render_gs_dict(
    gs_dict: T.Dict[str, torch.Tensor],
    H_c2w: torch.Tensor,  # (q, 4, 4)
    intrinsic: torch.Tensor,  # (q, 3, 3)
    width_px: int,
    height_px: int,
    mip_kernel_size: float = 0.1,
) -> T.Dict[str, torch.Tensor]:
    """Rasterize one set of gaussians at ``q`` cameras with LiTo's own gsplat wrapper.

    Mirrors ``lito.trainers.lito_trainer.LightTokenizationTrainer.render_gaussians``
    (same ``plibs.gs_utils.render_3dgs_gsplat`` call, same per-camera python loop, same
    tf32/autocast handling), but takes a plain dict so no LiTo model has to be loaded.

    Returns:
        ``{premultiplied_rgb (1, q, h, w, 3rgb), alpha (1, q, h, w, 1)}`` in [0, 1].
    """
    rgbs: T.List[torch.Tensor] = []
    alphas: T.List[torch.Tensor] = []
    for iq in range(H_c2w.shape[0]):
        out = gs_utils.render_3dgs_gsplat(
            H_c2w=H_c2w[iq],  # (4, 4)
            intrinsic=intrinsic[iq],  # (3, 3)
            width_px=width_px,
            height_px=height_px,
            sh_degree=0,
            xyz_w=gs_dict["xyz_w"],  # (n, 3)
            scaling=gs_dict["scaling"],  # (n, 3)
            quaternion=gs_dict["quaternion"],  # (n, 4wxyz)
            opacity=gs_dict["opacity"],  # (n, 1)
            rgb_sh=gs_dict["rgb_sh"],  # (n, 1, 3rgb)
            render_depth=False,
            mip_kernel_size=mip_kernel_size,
        )
        rgbs.append(out["premultiplied_rgb"])  # (h, w, 3)
        alphas.append(out["alpha"])  # (h, w, 1)
    return dict(
        premultiplied_rgb=torch.stack(rgbs, dim=0).unsqueeze(0),  # (1, q, h, w, 3rgb)
        alpha=torch.stack(alphas, dim=0).unsqueeze(0),  # (1, q, h, w, 1)
    )


def _scaled_intrinsic(intrinsic: torch.Tensor, factor: float) -> torch.Tensor:
    """Rescale a pinhole intrinsic (3, 3) for an image resized by ``factor``."""
    out = intrinsic.clone()
    out[0, 0] *= factor
    out[1, 1] *= factor
    out[0, 2] *= factor
    out[1, 2] *= factor
    return out


def _mask_bbox(alpha: torch.Tensor, thresh: float = 0.5) -> T.Optional[T.Tuple[float, float, float, float]]:
    """Axis-aligned bbox of ``alpha > thresh``, as ``(u_center, v_center, half_w, half_h)`` px.

    Args:
        alpha: (h, w) in [0, 1].

    Returns:
        None when the mask is empty.
    """
    ys, xs = torch.where(alpha > thresh)
    if ys.numel() == 0:
        return None
    u0, u1 = xs.min().item(), xs.max().item()
    v0, v1 = ys.min().item(), ys.max().item()
    return (u0 + u1 + 1) / 2.0, (v0 + v1 + 1) / 2.0, (u1 - u0 + 1) / 2.0, (v1 - v0 + 1) / 2.0


def _subsample(x: torch.Tensor, max_rows: int = 1_000_000) -> torch.Tensor:
    """Deterministic strided subsample of ``x`` (n, d) down to at most ``max_rows`` rows.

    Strided rather than random so repeated runs produce identical numbers
    (``torch.quantile`` also refuses inputs beyond ~16M elements).
    """
    if x.shape[0] <= max_rows:
        return x
    return x[:: (x.shape[0] + max_rows - 1) // max_rows]


def _robust_radius(xyz: torch.Tensor, quantile: float = 0.99) -> float:
    """Radius of ``xyz`` (n, 3) about the origin at ``quantile``, robust to floaters."""
    if xyz.numel() == 0:
        return 1.0
    norms = _subsample(xyz).norm(dim=-1)  # (n',)
    return max(float(torch.quantile(norms, quantile).item()), 1e-6)


def _active_mask(opacity: torch.Tensor, thresh: float) -> torch.Tensor:
    """``opacity (n, 1) > thresh``, falling back to "everything" if that is empty."""
    mask = opacity.reshape(-1) > thresh  # (n,)
    if not bool(mask.any()):
        return torch.ones_like(mask)
    return mask


def _bbox_center(xyz: torch.Tensor, quantile: float = 0.01) -> torch.Tensor:
    """Robust bbox center of ``xyz`` (n, 3) -> (3,), clipping ``quantile`` on each side."""
    if xyz.numel() == 0:
        return torch.zeros(3, device=xyz.device, dtype=xyz.dtype)
    sample = _subsample(xyz)
    lo = torch.quantile(sample, quantile, dim=0)  # (3,)
    hi = torch.quantile(sample, 1.0 - quantile, dim=0)  # (3,)
    return (lo + hi) / 2.0


def _init_similarity_from_mask(
    xyz_oriented: torch.Tensor,  # (n, 3) rotated into world axes, centered on the object
    alpha_gt: torch.Tensor,  # (h, w)
    H_c2w: torch.Tensor,  # (4, 4)
    intrinsic: torch.Tensor,  # (3, 3)
) -> T.Tuple[float, torch.Tensor]:
    """Closed-form ``(scale, translation)`` init from the conditioning mask's bbox.

    Places the object's center on the camera ray through the mask bbox center, at the
    distance the camera already looks at (``|t_c2w|``, since LiTo's frame centers
    objects on the world origin), and picks the scale that makes the object's
    apparent radius match the mask's bbox radius under the thin-object approximation
    ``r_px ~= f * s * r_3d / d``.

    Returns:
        ``(scale, translation (3,))``.
    """
    device, dtype = xyz_oriented.device, xyz_oriented.dtype
    cam_center = H_c2w[:3, 3].to(dtype)  # (3,)
    distance = max(float(cam_center.norm().item()), 1e-6)
    fx, fy = float(intrinsic[0, 0]), float(intrinsic[1, 1])
    cx, cy = float(intrinsic[0, 2]), float(intrinsic[1, 2])
    focal = 0.5 * (fx + fy)

    radius_3d = _robust_radius(xyz_oriented)
    bbox = _mask_bbox(alpha_gt)
    if bbox is None:
        # Empty conditioning mask: fall back to "unit object at the origin".
        return 1.0 / radius_3d, torch.zeros(3, device=device, dtype=dtype)
    u_c, v_c, half_w, half_h = bbox
    radius_px = max(half_w, half_h)
    scale = radius_px * distance / (focal * radius_3d)

    # Object center on the ray through the mask bbox center, at range `distance`.
    ray_cam = torch.tensor([(u_c - cx) / fx, (v_c - cy) / fy, 1.0], device=device, dtype=dtype)  # (3,)
    ray_cam = ray_cam / ray_cam.norm()
    center_cam = ray_cam * distance  # (3,)
    translation = H_c2w[:3, :3].to(dtype) @ center_cam + cam_center  # (3,)
    return float(scale), translation


def _alpha_iou(alpha: torch.Tensor, alpha_gt: torch.Tensor, thresh: float = 0.5) -> float:
    """Hard IoU between two (h, w) alpha maps."""
    a = alpha > thresh
    b = alpha_gt > thresh
    union = int((a | b).sum().item())
    if union == 0:
        return 0.0
    return int((a & b).sum().item()) / union


def fit_similarity_to_mask(
    local: T.Dict[str, torch.Tensor],
    rot_tot: torch.Tensor,  # (3, 3)
    center_local: torch.Tensor,  # (3,)
    alpha_gt: torch.Tensor,  # (h, w) conditioning-view alpha in [0, 1]
    H_c2w: torch.Tensor,  # (4, 4) conditioning camera
    intrinsic: torch.Tensor,  # (3, 3) conditioning camera, at (h, w)
    init: T.Optional[T.Tuple[float, torch.Tensor]] = None,
    steps: int = 200,
    lr: float = 0.03,
    render_px: int = 256,
    depth_prior: float = 1.0,
    mip_kernel_size: float = 0.1,
) -> T.Dict[str, T.Any]:
    """Solve uniform scale + translation so the silhouette matches the conditioning mask.

    Renders only the alpha channel through the same gsplat path as `render_gs_dict`, at a
    reduced resolution, and maximizes a soft IoU against the (area-downsampled)
    conditioning alpha with Adam over ``(log scale, translation)``. Soft IoU beats a
    plain L1 here because the object covers a small fraction of the frame, so an L1 is
    dominated by the (already correct) empty background.

    Only the conditioning view is used, i.e. only information SAM3D was already given.
    One view cannot separate "smaller and nearer" from "bigger and farther", so that one
    direction is regularized instead of observed: ``depth_prior`` penalizes
    ``log(d / d0)^2`` where ``d`` is the camera-to-object-center distance and ``d0`` is
    the camera's distance to the world origin. That is a property of LiTo's frame (objects
    are normalized around the origin, which the camera looks at), not of the object being
    aligned, so it leaks nothing. Measured against synthetic ground truth (4 objects), the
    prior lifts novel-view
    silhouette IoU from 0.89x to 0.91x of a perfect placement and the worst case from
    0.77x to 0.83x; ``steps=200, lr=0.03, depth_prior=1.0`` was the best setting tried.

    Returns:
        ``{scale (float), translation (3,), iou (float), iou_init (float), steps (int)}``.
    """
    device, dtype = local["xyz"].device, torch.float32
    h, w = alpha_gt.shape[-2], alpha_gt.shape[-1]
    xyz_centered = (local["xyz"] - center_local.reshape(1, 3)).to(dtype)  # (n, 3)
    rot_tot = rot_tot.to(dtype)
    xyz_oriented = (xyz_centered @ rot_tot.t()).detach()  # (n, 3) world axes, object-centered

    if init is None:
        init_scale, init_translation = _init_similarity_from_mask(xyz_oriented, alpha_gt, H_c2w, intrinsic)
    else:
        init_scale, init_translation = float(init[0]), init[1].to(device=device, dtype=dtype)

    factor = min(1.0, render_px / float(max(h, w)))
    render_h, render_w = max(int(round(h * factor)), 8), max(int(round(w * factor)), 8)
    intrinsic_lr = _scaled_intrinsic(intrinsic.to(dtype), factor).unsqueeze(0)  # (1, 3, 3)
    H_c2w_lr = H_c2w.to(dtype).unsqueeze(0)  # (1, 4, 4)
    target = torch.nn.functional.interpolate(
        alpha_gt.reshape(1, 1, h, w).to(dtype), size=(render_h, render_w), mode="area"
    ).reshape(render_h, render_w)  # (h', w')

    cam_center = H_c2w[:3, 3].to(dtype)  # (3,)
    reference_distance = max(float(cam_center.norm().item()), 1e-6)

    # Alpha-only render: gs_utils needs some color channel, so feed a constant.
    white = torch.ones_like(local["rgb"])  # (n, 3)

    def _render_alpha(scale: torch.Tensor, translation: torch.Tensor) -> torch.Tensor:
        gs_dict = dict(
            xyz_w=scale * xyz_oriented + translation.reshape(1, 3),  # (n, 3)
            scaling=local["scaling"] * scale,  # (n, 3)
            quaternion=local["quaternion"],  # (n, 4wxyz) orientation is irrelevant up to R_tot
            opacity=local["opacity"],  # (n, 1)
            rgb_sh=white.unsqueeze(-2),  # (n, 1, 3)
        )
        out = render_gs_dict(gs_dict, H_c2w_lr, intrinsic_lr, render_w, render_h, mip_kernel_size)
        return out["alpha"][0, 0, ..., 0]  # (h', w')

    log_scale = torch.tensor(float(np.log(max(init_scale, 1e-8))), device=device, dtype=dtype, requires_grad=True)
    translation = init_translation.clone().to(device=device, dtype=dtype).requires_grad_(True)

    with torch.no_grad():
        iou_init = _alpha_iou(_render_alpha(log_scale.exp(), translation), target)

    best = (iou_init, float(log_scale.exp().item()), translation.detach().clone())
    if steps > 0:
        # `translation` moves in world units (object radius ~1), `log_scale` in log units;
        # a single lr for both is fine at this magnitude.
        optimizer = torch.optim.Adam([log_scale, translation], lr=lr)
        with torch.enable_grad():
            for step in range(steps):
                optimizer.zero_grad(set_to_none=True)
                alpha = _render_alpha(log_scale.exp(), translation)
                intersection = (alpha * target).sum()
                union = (alpha + target - alpha * target).sum()
                loss = 1.0 - (intersection + 1e-6) / (union + 1e-6)  # soft IoU
                if depth_prior > 0:
                    distance = (translation - cam_center).norm()
                    loss = loss + depth_prior * torch.log(distance / reference_distance) ** 2
                loss.backward()
                optimizer.step()
                if (step + 1) % 25 == 0 or step == steps - 1:
                    with torch.no_grad():
                        iou = _alpha_iou(_render_alpha(log_scale.exp(), translation), target)
                    if iou > best[0]:
                        best = (iou, float(log_scale.exp().item()), translation.detach().clone())

    iou, scale, translation_out = best
    return dict(
        scale=scale,
        translation=translation_out,
        iou=float(iou),
        iou_init=float(iou_init),
        steps=int(steps),
    )


def align_gaussians(
    out: T.Dict[str, T.Any],
    H_c2w_cond: torch.Tensor,  # (4, 4)
    intrinsic_cond: torch.Tensor,  # (3, 3)
    alpha_cond: torch.Tensor,  # (h, w) conditioning-view alpha in [0, 1]
    mode: str = "fit",
    fit_steps: int = 200,
    fit_lr: float = 0.03,
    fit_render_px: int = 256,
    fit_depth_prior: float = 1.0,
    opacity_thresh: float = 0.5,
    mip_kernel_size: float = 0.1,
) -> T.Tuple[T.Dict[str, torch.Tensor], T.Dict[str, T.Any]]:
    """Convert one SAM3D output into a ``gs_dict`` in LiTo's world frame.

    Args:
        out: SAM3D's raw output dict (needs ``gaussian``; ``rotation``/``translation``/
            ``scale`` too unless the pose decoder is disabled).
        H_c2w_cond / intrinsic_cond: the conditioning camera, in the sample's world frame.
        alpha_cond: conditioning-view alpha, used by the silhouette fit.
        mode: one of `ALIGN_MODES`.

    Returns:
        ``(gs_dict, info)`` where ``gs_dict`` is ready for `render_gs_dict` and ``info``
        records the solved transform + fit diagnostics.
    """
    assert mode in ALIGN_MODES, f"{mode=}"
    gs = out["gaussian"][0]
    local = gaussian_to_local(gs)
    device = local["xyz"].device
    H_c2w_cond = H_c2w_cond.to(device=device, dtype=torch.float32)
    intrinsic_cond = intrinsic_cond.to(device=device, dtype=torch.float32)
    alpha_cond = alpha_cond.to(device=device, dtype=torch.float32)

    rot_l2c, pred_scale, pred_translation = predicted_l2c(out, device)
    rot_tot = world_rotation(rot_l2c, H_c2w_cond)  # (3, 3)
    info: T.Dict[str, T.Any] = dict(
        align_mode=mode,
        num_gaussians=int(local["xyz"].shape[0]),
        predicted_scale=float(pred_scale),
    )

    if mode == "pose":
        center_local = torch.zeros(3, device=device, dtype=torch.float32)
        scale = torch.tensor(pred_scale, device=device, dtype=torch.float32)
        translation = world_translation(pred_translation, H_c2w_cond)
    else:
        active = _active_mask(local["opacity"], opacity_thresh)  # (n,)
        center_local = _bbox_center(local["xyz"][active])  # (3,)
        init = None
        if mode == "pose_fit":
            # Re-express the predicted pose about the recentered object.
            init_translation = world_translation(pred_translation, H_c2w_cond)
            init_translation = init_translation + pred_scale * (rot_tot @ center_local)
            init = (pred_scale, init_translation)
        fit = fit_similarity_to_mask(
            local,
            rot_tot=rot_tot,
            center_local=center_local,
            alpha_gt=alpha_cond,
            H_c2w=H_c2w_cond,
            intrinsic=intrinsic_cond,
            init=init,
            steps=fit_steps,
            lr=fit_lr,
            render_px=fit_render_px,
            depth_prior=fit_depth_prior,
            mip_kernel_size=mip_kernel_size,
        )
        scale = torch.tensor(fit["scale"], device=device, dtype=torch.float32)
        translation = fit["translation"].to(device=device, dtype=torch.float32)
        info.update(fit_iou=fit["iou"], fit_iou_init=fit["iou_init"], fit_steps=fit["steps"])

    gs_dict = make_gs_dict(local, rot_tot, scale, translation, center_local=center_local)
    info.update(
        scale=float(scale.item()),
        translation=[float(x) for x in translation.reshape(3).tolist()],
        center_local=[float(x) for x in center_local.reshape(3).tolist()],
        rotation=rot_tot.tolist(),  # (3, 3) local -> world; every mode keeps the predicted one
    )
    return gs_dict, info
