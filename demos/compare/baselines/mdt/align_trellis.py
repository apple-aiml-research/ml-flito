#
# For licensing see accompanying LICENSE file.
# Copyright (C) 2026 Apple Inc. All Rights Reserved.
#
"""Put TRELLIS / MDT-dist gaussians into LiTo's world frame.

Why this is harder than `baselines.sam3d.align`
------------------------------------------------
LiTo's world frame is *camera-anchored*: the conditioning pinhole sits at ``(r, 0, 0)`` looking at
the origin with world up ``+z`` (`compare_demo.alignment.canonical_cond_camera`). LiTo's generator
was trained in exactly that frame, so it emits gaussians that are already registered to the
conditioning view.

TRELLIS emits into its **canonical asset frame** -- the ``[-0.5, 0.5]^3`` cube its sparse-structure
grid lives in, z-up, with training cameras orbiting at ``r * (sin yaw cos pitch, cos yaw cos pitch,
sin pitch)`` and up ``+z`` (``trellis/utils/render_utils.py``). Two things follow:

* Scale and translation are **unrecoverable from the output**: ``preprocess_image`` crops the
  conditioning image to its alpha bbox with a 1.2x margin and resizes to 518x518, so the model never
  sees a focal length or an image position. This is the same 4-DOF gap
  `baselines.sam3d.align.fit_similarity_to_mask` already solves.
* **Rotation is unrecoverable too**, unlike SAM3D, which predicts a pose whose rotation part is
  gauge-free. TRELLIS predicts no pose at all; the only link between its canonical frame and the
  conditioning camera is whatever canonical-orientation prior the model learned. So the residual
  rotation has to be solved for as well.

What this module solves it with
-------------------------------
**Only the conditioning view** -- the RGBA image the model itself was given, plus the camera that
took it. No depth, no ground-truth geometry, no novel view: the same information budget as
`baselines.sam3d.align`'s ``fit`` mode, and as LiTo itself. The one thing this placement uses that is
not "the image" is the frame's convention that objects are normalized around the world origin, which
enters as `fit_depth_prior` (identical for every method, not a property of the object).

Parametrization: hypothesize that the conditioning camera views the object from ``(yaw, pitch)`` in
TRELLIS's own orbit convention. With ``R_c2t = look_at(orbit(yaw, pitch), origin, +z)`` (OpenCV
camera axes, matching `plibs.structures.Camera` and therefore LiTo's ``H_c2w``), the
canonical->world rotation is

    ``R_tot = R_c2w_cond @ R_c2t^T``                                                 (1)

``yaw`` covers the azimuth the model had to guess; ``pitch`` covers the elevation folded into the
object's tilt. Roll is zero *by construction* of both conventions -- TRELLIS renders with up ``+z``
and LiTo's conditioning camera has up ``+z`` -- so the coarse stage searches 2 DOF, and the refine
stage then relaxes to full SO(3) so an object the model got slightly off-axis is not penalized for
it.

Alignment modes
---------------
``search_fit`` (default)
    Coarse (yaw, pitch) grid scored on the conditioning view, then a continuous refine of rotation +
    scale + translation.
``search``
    Coarse grid only, then `baselines.sam3d.align.fit_similarity_to_mask` for scale + translation.
    Cheaper, and shows how much the refine buys.
"""

import typing as T

import numpy as np

import torch

# The gaussian -> tensors -> render path is shared with the SAM3D alignment, so both methods are
# placed and rasterized by the same code.
from baselines.sam3d.align import (
    _active_mask,
    _alpha_iou,
    _bbox_center,
    _init_similarity_from_mask,
    _scaled_intrinsic,
    _subsample,
    fit_similarity_to_mask,
    gaussian_to_local,
    make_gs_dict,
    render_gs_dict,
)
from plibs import linalg_utils

TRELLIS_ALIGN_MODES = ("search_fit", "search")


def look_at_rotation(
    eye: torch.Tensor,  # (3,)
    target: torch.Tensor,  # (3,)
    up: torch.Tensor,  # (3,)
) -> torch.Tensor:
    """Camera->world rotation for a camera at ``eye`` looking at ``target``, OpenCV axes.

    OpenCV convention (the one `plibs.structures.Camera` and LiTo's ``H_c2w`` use): ``+x``
    right, ``+y`` down, ``+z`` forward. Returned with those three axes as *columns*, so
    ``X_world = R @ X_cam``.

    Returns:
        (3, 3).
    """
    forward = target - eye  # (3,)
    forward = forward / forward.norm().clamp_min(1e-12)
    if forward.cross(up, dim=-1).norm() < 1e-6:
        raise ValueError("look_at_rotation: viewing direction is parallel to `up` (roll is undefined)")
    right = torch.linalg.cross(forward, up)  # (3,)
    right = right / right.norm().clamp_min(1e-12)
    down = torch.linalg.cross(forward, right)  # (3,) already unit: forward _|_ right
    return torch.stack([right, down, forward], dim=-1)  # (3, 3) columns


def trellis_orbit_eye(yaw: float, pitch: float, device, dtype=torch.float32) -> torch.Tensor:
    """TRELLIS's own orbit position for ``(yaw, pitch)`` at unit radius.

    Copied from ``trellis/utils/render_utils.py::yaw_pitch_r_fov_to_extrinsics_intrinsics``,
    which is also what ``dataset_toolkits/render.py`` used to produce the training views.

    Returns:
        (3,) in TRELLIS's canonical frame.
    """
    return torch.tensor(
        [np.sin(yaw) * np.cos(pitch), np.cos(yaw) * np.cos(pitch), np.sin(pitch)],
        device=device,
        dtype=dtype,
    )


def canonical_to_world_rotation(
    H_c2w_cond: torch.Tensor,  # (4, 4)
    yaw: float,
    pitch: float,
) -> torch.Tensor:
    """Equation (1): the TRELLIS-canonical -> LiTo-world rotation for one hypothesis.

    Args:
        H_c2w_cond: (4, 4) conditioning camera in LiTo's world frame.
        yaw / pitch: the hypothesized viewing direction, in TRELLIS's orbit convention.

    Returns:
        (3, 3) ``R_tot``.
    """
    device, dtype = H_c2w_cond.device, torch.float32
    up = torch.tensor([0.0, 0.0, 1.0], device=device, dtype=dtype)
    eye = trellis_orbit_eye(yaw, pitch, device=device, dtype=dtype)  # (3,)
    rot_c2t = look_at_rotation(eye, torch.zeros(3, device=device, dtype=dtype), up)  # (3, 3)
    return H_c2w_cond[:3, :3].to(dtype) @ rot_c2t.t()  # (3, 3)


def hypothesis_grid(
    num_yaw: int = 24, num_pitch: int = 7, max_pitch_deg: float = 60.0
) -> T.List[T.Tuple[float, float]]:
    """``(yaw, pitch)`` hypotheses, in radians.

    ``yaw`` wraps the full circle (the azimuth the model had to guess). ``pitch`` spans
    ``+-max_pitch_deg``: TRELLIS's training views are area-uniform over the whole sphere
    (``sphere_hammersley_sequence``), but the poles are both rare and degenerate for a
    zero-roll parametrization, and the refine stage covers the remainder.
    """
    yaws = np.linspace(0.0, 2.0 * np.pi, num=num_yaw, endpoint=False)
    if num_pitch <= 1:
        pitches = np.array([0.0])
    else:
        pitches = np.deg2rad(np.linspace(-max_pitch_deg, max_pitch_deg, num=num_pitch))
    return [(float(y), float(p)) for p in pitches for y in yaws]


def _bbox_crop(
    rgb: torch.Tensor,  # (h, w, 3rgb) premultiplied
    alpha: torch.Tensor,  # (h, w)
    out_px: int = 64,
    margin: float = 1.2,
) -> torch.Tensor:
    """Square crop about the alpha bbox, resampled to ``out_px``. (out_px, out_px, 4rgba).

    This is deliberately TRELLIS's *own* framing — ``preprocess_image`` crops to the alpha
    bbox with a 1.2x margin and resizes to a square — so a hypothesis is scored on the
    picture the model would have been shown, not on where the crude bbox init happened to
    put it. Removing translation and scale from the comparison is what makes the coarse
    ranking work at all; see `_CondView.crop_score`.

    An empty mask yields zeros, which simply scores badly.
    """
    ys, xs = torch.where(alpha > 0.5)
    if ys.numel() == 0:
        return torch.zeros(out_px, out_px, 4, device=rgb.device, dtype=rgb.dtype)
    center_y = float(ys.min() + ys.max()) / 2.0
    center_x = float(xs.min() + xs.max()) / 2.0
    half = max(float(ys.max() - ys.min()), float(xs.max() - xs.min())) / 2.0 * margin
    half = max(half, 2.0)
    h, w = alpha.shape[-2], alpha.shape[-1]
    lin = torch.linspace(-1, 1, out_px, device=rgb.device, dtype=rgb.dtype)
    grid_y, grid_x = torch.meshgrid(lin, lin, indexing="ij")
    sample_y = (center_y + grid_y * half) / (h - 1) * 2 - 1
    sample_x = (center_x + grid_x * half) / (w - 1) * 2 - 1
    grid = torch.stack([sample_x, sample_y], dim=-1).unsqueeze(0)  # (1, out, out, 2)
    image = torch.cat([rgb, alpha.unsqueeze(-1)], dim=-1).permute(2, 0, 1).unsqueeze(0)  # (1, 4, h, w)
    return torch.nn.functional.grid_sample(image, grid, mode="bilinear", align_corners=True, padding_mode="zeros")[
        0
    ].permute(1, 2, 0)  # (out, out, 4rgba)


class _CondView:
    """The conditioning view at search resolution, plus the render call that matches it.

    Everything the placement is allowed to look at lives in here: the premultiplied RGB and
    the alpha of the image the model was given, and the camera that took it. Holding it in
    one object keeps that budget auditable.
    """

    def __init__(
        self,
        rgb_premul: torch.Tensor,  # (h, w, 3rgb) ground truth, premultiplied on black
        alpha: torch.Tensor,  # (h, w) in [0, 1]
        H_c2w: torch.Tensor,  # (4, 4)
        intrinsic: torch.Tensor,  # (3, 3) at (h, w)
        render_px: int,
        mip_kernel_size: float = 0.1,
        crop_px: int = 64,
        crop_margin: float = 1.2,
    ):
        dtype = torch.float32
        h, w = alpha.shape[-2], alpha.shape[-1]
        factor = min(1.0, render_px / float(max(h, w)))
        self.height = max(int(round(h * factor)), 8)
        self.width = max(int(round(w * factor)), 8)
        self.intrinsic = _scaled_intrinsic(intrinsic.to(dtype), factor).unsqueeze(0)  # (1, 3, 3)
        self.H_c2w = H_c2w.to(dtype).unsqueeze(0)  # (1, 4, 4)
        self.mip_kernel_size = mip_kernel_size
        self.crop_px = crop_px
        self.crop_margin = crop_margin
        self.target_alpha = torch.nn.functional.interpolate(
            alpha.reshape(1, 1, h, w).to(dtype), size=(self.height, self.width), mode="area"
        ).reshape(self.height, self.width)  # (h', w')
        self.target_rgb = (
            torch.nn.functional.interpolate(
                rgb_premul.permute(2, 0, 1).reshape(1, 3, h, w).to(dtype), size=(self.height, self.width), mode="area"
            )
            .reshape(3, self.height, self.width)
            .permute(1, 2, 0)
        )  # (h', w', 3rgb)
        self.target_crop = _bbox_crop(self.target_rgb, self.target_alpha, crop_px, crop_margin)  # (c, c, 4)
        # Scale of the target's own colours, so the RGB error below is relative: a dark
        # object would otherwise produce a near-zero L1 for *every* hypothesis and leave
        # the ranking to noise.
        self.target_magnitude = float(self.target_crop[..., :3].abs().mean().item()) + 1e-3
        self.cam_center = H_c2w[:3, 3].to(dtype)  # (3,)
        self.reference_distance = max(float(self.cam_center.norm().item()), 1e-6)

    def render(
        self,
        xyz: torch.Tensor,  # (n, 3) already in world coordinates
        scaling: torch.Tensor,  # (n, 3)
        quaternion: torch.Tensor,  # (n, 4wxyz)
        opacity: torch.Tensor,  # (n, 1)
        rgb: torch.Tensor,  # (n, 3rgb)
    ) -> T.Tuple[torch.Tensor, torch.Tensor]:
        """Rasterize at the conditioning camera. Returns ``(alpha (h', w'), rgb (h', w', 3))``."""
        out = render_gs_dict(
            dict(xyz_w=xyz, scaling=scaling, quaternion=quaternion, opacity=opacity, rgb_sh=rgb.unsqueeze(-2)),
            self.H_c2w,
            self.intrinsic,
            self.width,
            self.height,
            self.mip_kernel_size,
        )
        return out["alpha"][0, 0, ..., 0], out["premultiplied_rgb"][0, 0]  # (h', w'), (h', w', 3)

    def crop_score(self, alpha: torch.Tensor, rgb: torch.Tensor, crop_iou_weight: float = 0.5) -> float:
        """Rank a rotation hypothesis, *independently of where it was placed*.

        Both images are re-cropped to their own alpha bbox and resampled to a common
        square, so a hypothesis is judged on what the object looks like from that
        direction rather than on how well the closed-form bbox init happened to position
        it. Measured over 8 objects with the ground-truth Chamfer as the reference, this
        finds a near-optimal hypothesis in its top 3 (1.04x the best achievable Chamfer)
        where scoring the un-cropped frame reaches only 1.32x.

        The main term is the premultiplied-RGB error relative to the target's own colour
        magnitude — premultiplied RGB is black outside the object, so it already fuses
        silhouette and texture. ``crop_iou_weight`` adds an explicit silhouette term, which
        is what carries an untextured object where the RGB error is uninformative.
        """
        crop = _bbox_crop(rgb, alpha, self.crop_px, self.crop_margin)  # (c, c, 4)
        l1 = float((crop[..., :3] - self.target_crop[..., :3]).abs().mean().item()) / self.target_magnitude
        intersection = (crop[..., 3] * self.target_crop[..., 3]).sum()
        union = (crop[..., 3] + self.target_crop[..., 3] - crop[..., 3] * self.target_crop[..., 3]).sum()
        iou = float((intersection / union.clamp_min(1e-6)).item())
        return crop_iou_weight * iou - l1

    def score(self, alpha: torch.Tensor, rgb: torch.Tensor, rgb_weight: float) -> float:
        """Hard silhouette IoU penalized by the premultiplied-RGB L1, *in place*.

        Unlike `crop_score` this does compare absolute positions, which is what you want
        once a candidate has actually been placed: it is the quantity the refine improves
        and the one used to choose between refined candidates.
        """
        iou = _alpha_iou(alpha, self.target_alpha)
        l1 = float((rgb - self.target_rgb).abs().mean().item())
        return iou - rgb_weight * l1

    def soft_loss(self, alpha: torch.Tensor, rgb: torch.Tensor, rgb_weight: float) -> torch.Tensor:
        """Differentiable counterpart of `score`: soft IoU + weighted RGB L1."""
        intersection = (alpha * self.target_alpha).sum()
        union = (alpha + self.target_alpha - alpha * self.target_alpha).sum()
        soft_iou = (intersection + 1e-6) / (union + 1e-6)
        return (1.0 - soft_iou) + rgb_weight * (rgb - self.target_rgb).abs().mean()


def _oriented(local: T.Dict[str, torch.Tensor], rot: torch.Tensor, center: torch.Tensor) -> torch.Tensor:
    """``(X - center) @ R^T`` — the object centered and rotated into world axes. (n, 3)."""
    return (local["xyz"] - center.reshape(1, 3)) @ rot.t()


@torch.no_grad()
def coarse_search(
    local: T.Dict[str, torch.Tensor],
    center_local: torch.Tensor,  # (3,)
    view: _CondView,
    H_c2w_cond: torch.Tensor,  # (4, 4)
    intrinsic_cond: torch.Tensor,  # (3, 3) at the full conditioning resolution
    alpha_cond: torch.Tensor,  # (h, w)
    grid: T.Sequence[T.Tuple[float, float]],
    crop_iou_weight: float = 0.5,
    top_k: int = 3,
) -> T.List[T.Dict[str, T.Any]]:
    """Score every ``(yaw, pitch)`` hypothesis on the conditioning view; keep the best few.

    Each hypothesis fixes the rotation; scale and translation come from the closed-form
    mask-bbox init (`baselines.sam3d.align._init_similarity_from_mask`). That init is crude, so
    hypotheses are ranked with `_CondView.crop_score`, which re-crops both images to their
    own bbox first and therefore judges the *viewing direction* rather than the placement
    it happened to get. Ranking on the un-cropped frame instead puts the best available
    hypothesis around 30th out of 168 (measured against the ground-truth Chamfer); with the
    crop it is essentially always in the top 3.

    Returns:
        ``top_k`` dicts ``{yaw, pitch, rot (3, 3), scale, translation (3,), score}``,
        best first.
    """
    results: T.List[T.Dict[str, T.Any]] = []
    for yaw, pitch in grid:
        rot = canonical_to_world_rotation(H_c2w_cond, yaw, pitch)  # (3, 3)
        xyz_oriented = _oriented(local, rot, center_local)  # (n, 3)
        scale, translation = _init_similarity_from_mask(xyz_oriented, alpha_cond, H_c2w_cond, intrinsic_cond)
        alpha, rgb = view.render(
            xyz=scale * xyz_oriented + translation.reshape(1, 3),
            scaling=local["scaling"] * scale,
            quaternion=local["quaternion"],
            opacity=local["opacity"],
            rgb=local["rgb"],
        )
        results.append(
            dict(
                yaw=float(yaw),
                pitch=float(pitch),
                rot=rot,
                scale=float(scale),
                translation=translation,
                score=view.crop_score(alpha, rgb, crop_iou_weight),
            )
        )
    results.sort(key=lambda r: -r["score"])
    return results[: max(1, top_k)]


def refine_pose(
    local: T.Dict[str, torch.Tensor],
    center_local: torch.Tensor,  # (3,)
    view: _CondView,
    init_rot: torch.Tensor,  # (3, 3)
    init_scale: float,
    init_translation: torch.Tensor,  # (3,)
    steps: int = 150,
    lr: float = 0.03,
    rot_lr: float = 0.02,
    rgb_weight: float = 1.0,
    depth_prior: float = 1.0,
) -> T.Dict[str, T.Any]:
    """Adam over (rotation, log scale, translation) against the conditioning view.

    The rotation is carried as a quaternion (normalized on every use) rather than a 6D or
    matrix parametrization, because the gaussians' own orientations have to be rotated by
    the same amount and ``quaternion_multiply`` is the cheap, numerically clean way to do
    that: no ``matrix_to_quaternion`` in the graph.

    ``depth_prior`` is the same regularizer `baselines.sam3d.align.fit_similarity_to_mask` uses:
    one view cannot separate "smaller and nearer" from "bigger and farther", so that single
    direction is pulled toward the camera-to-origin distance -- a property of LiTo's frame
    (the camera looks at the origin, objects are normalized around it), identical for
    every method.

    Returns:
        ``{rot (3, 3), scale, translation (3,), score, score_init, steps}``.
    """
    from pytorch3d.transforms import matrix_to_quaternion, quaternion_multiply, quaternion_to_matrix

    device, dtype = local["xyz"].device, torch.float32
    xyz_centered = (local["xyz"] - center_local.reshape(1, 3)).to(dtype).detach()  # (n, 3)
    scaling = local["scaling"].to(dtype)
    quaternion_local = local["quaternion"].to(dtype)
    opacity = local["opacity"].to(dtype)
    rgb = local["rgb"].to(dtype)

    quat = matrix_to_quaternion(init_rot.to(dtype).unsqueeze(0)).reshape(4).clone().requires_grad_(True)  # (4wxyz)
    log_scale = torch.tensor(float(np.log(max(init_scale, 1e-8))), device=device, dtype=dtype, requires_grad=True)
    translation = init_translation.clone().to(device=device, dtype=dtype).requires_grad_(True)

    def _place() -> T.Tuple[torch.Tensor, torch.Tensor]:
        q = quat / quat.norm().clamp_min(1e-12)  # (4,)
        rot = quaternion_to_matrix(q.unsqueeze(0))[0]  # (3, 3)
        scale = log_scale.exp()
        xyz_w = scale * (xyz_centered @ rot.t()) + translation.reshape(1, 3)  # (n, 3)
        quaternion_w = quaternion_multiply(q.reshape(1, 4).expand_as(quaternion_local), quaternion_local)  # (n, 4)
        return view.render(xyz_w, scaling * scale, quaternion_w, opacity, rgb)

    def _snapshot() -> T.Dict[str, T.Any]:
        q = (quat / quat.norm().clamp_min(1e-12)).detach()
        return dict(
            rot=quaternion_to_matrix(q.unsqueeze(0))[0].detach().clone(),
            scale=float(log_scale.exp().item()),
            translation=translation.detach().clone(),
        )

    with torch.no_grad():
        alpha, rgb_pred = _place()
        score_init = view.score(alpha, rgb_pred, rgb_weight)
    best = dict(score=score_init, **_snapshot())

    if steps > 0:
        optimizer = torch.optim.Adam([{"params": [quat], "lr": rot_lr}, {"params": [log_scale, translation], "lr": lr}])
        with torch.enable_grad():
            for step in range(steps):
                optimizer.zero_grad(set_to_none=True)
                alpha, rgb_pred = _place()
                loss = view.soft_loss(alpha, rgb_pred, rgb_weight)
                if depth_prior > 0:
                    distance = (translation - view.cam_center).norm()
                    loss = loss + depth_prior * torch.log(distance / view.reference_distance) ** 2
                loss.backward()
                optimizer.step()
                if (step + 1) % 25 == 0 or step == steps - 1:
                    with torch.no_grad():
                        alpha, rgb_pred = _place()
                        score = view.score(alpha, rgb_pred, rgb_weight)
                    if score > best["score"]:
                        best = dict(score=score, **_snapshot())

    best.update(score_init=float(score_init), steps=int(steps))
    return best


@linalg_utils.disable_tf32_and_autocast()
def align_gaussians_trellis(
    out: T.Dict[str, T.Any],
    H_c2w_cond: torch.Tensor,  # (4, 4)
    intrinsic_cond: torch.Tensor,  # (3, 3)
    alpha_cond: torch.Tensor,  # (h, w) conditioning-view alpha in [0, 1]
    rgb_cond: torch.Tensor,  # (h, w, 3rgb) conditioning-view straight RGB in [0, 1]
    mode: str = "search_fit",
    num_yaw: int = 24,
    num_pitch: int = 7,
    max_pitch_deg: float = 60.0,
    search_px: int = 128,
    search_top_k: int = 3,
    search_max_gaussians: int = 150_000,
    crop_px: int = 64,
    crop_iou_weight: float = 0.5,
    rgb_weight: float = 1.0,
    fit_steps: int = 150,
    fit_lr: float = 0.03,
    fit_rot_lr: float = 0.02,
    fit_render_px: int = 256,
    fit_depth_prior: float = 1.0,
    opacity_thresh: float = 0.5,
    mip_kernel_size: float = 0.1,
) -> T.Tuple[T.Dict[str, torch.Tensor], T.Dict[str, T.Any]]:
    """Convert one TRELLIS / MDT-dist output into a ``gs_dict`` in LiTo's world frame.

    Args:
        out: the runner's output dict (needs ``gaussian``).
        H_c2w_cond / intrinsic_cond: the conditioning camera in LiTo's world frame.
        alpha_cond / rgb_cond: the conditioning view -- the model's own input, and the only
            observation the placement is allowed to use.
        mode: one of `TRELLIS_ALIGN_MODES`.
        search_max_gaussians: the coarse search and the refine run on a strided subsample
            this size; the solved transform is then applied to every gaussian. A 96-128 px
            silhouette is saturated long before the full ~10^6 splats.

    Returns:
        ``(gs_dict, info)``: ``gs_dict`` is ready for ``baselines.sam3d.align.render_gs_dict``
        and ``info`` records the solved transform plus the search diagnostics.
    """
    assert mode in TRELLIS_ALIGN_MODES, f"{mode=}"
    gs = out["gaussian"][0]
    local = gaussian_to_local(gs)
    device = local["xyz"].device
    H_c2w_cond = H_c2w_cond.to(device=device, dtype=torch.float32)
    intrinsic_cond = intrinsic_cond.to(device=device, dtype=torch.float32)
    alpha_cond = alpha_cond.to(device=device, dtype=torch.float32)
    rgb_cond = rgb_cond.to(device=device, dtype=torch.float32)

    active = _active_mask(local["opacity"], opacity_thresh)  # (n,)
    center_local = _bbox_center(local["xyz"][active])  # (3,)
    info: T.Dict[str, T.Any] = dict(
        align_mode=mode,
        num_gaussians=int(local["xyz"].shape[0]),
    )

    # Subsample once for every stage of the solve; the result is applied to all gaussians.
    keep = torch.nonzero(active, as_tuple=False).reshape(-1)  # (n_active,)
    keep = _subsample(keep.reshape(-1, 1), search_max_gaussians).reshape(-1)  # (n_search,)
    search_local = {k: v[keep] for k, v in local.items()}
    info["num_gaussians_search"] = int(keep.numel())

    grid = hypothesis_grid(num_yaw=num_yaw, num_pitch=num_pitch, max_pitch_deg=max_pitch_deg)

    search_view = _CondView(
        rgb_premul=rgb_cond * alpha_cond.unsqueeze(-1),
        alpha=alpha_cond,
        H_c2w=H_c2w_cond,
        intrinsic=intrinsic_cond,
        render_px=search_px,
        mip_kernel_size=mip_kernel_size,
        crop_px=crop_px,
    )
    candidates = coarse_search(
        search_local,
        center_local=center_local,
        view=search_view,
        H_c2w_cond=H_c2w_cond,
        intrinsic_cond=intrinsic_cond,
        alpha_cond=alpha_cond,
        grid=grid,
        crop_iou_weight=crop_iou_weight,
        top_k=search_top_k if mode == "search_fit" else 1,
    )
    info.update(
        search_score=float(candidates[0]["score"]),
        search_hypotheses=len(grid),
    )

    best = candidates[0]
    if mode == "search_fit":
        # Refine each surviving hypothesis: a coarse grid can land the true pose in
        # second place, and a refine from the wrong basin never recovers.
        refine_view = _CondView(
            rgb_premul=rgb_cond * alpha_cond.unsqueeze(-1),
            alpha=alpha_cond,
            H_c2w=H_c2w_cond,
            intrinsic=intrinsic_cond,
            render_px=fit_render_px,
            mip_kernel_size=mip_kernel_size,
            crop_px=crop_px,
        )
        refined: T.List[T.Dict[str, T.Any]] = []
        for candidate in candidates:
            result = refine_pose(
                search_local,
                center_local=center_local,
                view=refine_view,
                init_rot=candidate["rot"],
                init_scale=candidate["scale"],
                init_translation=candidate["translation"],
                steps=fit_steps,
                lr=fit_lr,
                rot_lr=fit_rot_lr,
                rgb_weight=rgb_weight,
                depth_prior=fit_depth_prior,
            )
            result.update(yaw=candidate["yaw"], pitch=candidate["pitch"])
            refined.append(result)
        refined.sort(key=lambda r: -r["score"])
        best = refined[0]
        info.update(
            fit_score=float(best["score"]),
            fit_score_init=float(best["score_init"]),
            fit_steps=int(best["steps"]),
            refined_candidates=len(refined),
        )
        rot_tot = best["rot"]
        scale = torch.tensor(best["scale"], device=device, dtype=torch.float32)
        translation = best["translation"]
    else:
        # "search": rotation is fixed, solve the remaining 4 DOF with the very same silhouette
        # fit the SAM3D alignment uses.
        rot_tot = best["rot"]
        fit = fit_similarity_to_mask(
            search_local,
            rot_tot=rot_tot,
            center_local=center_local,
            alpha_gt=alpha_cond,
            H_c2w=H_c2w_cond,
            intrinsic=intrinsic_cond,
            init=(best["scale"], best["translation"]),
            steps=fit_steps,
            lr=fit_lr,
            render_px=fit_render_px,
            depth_prior=fit_depth_prior,
            mip_kernel_size=mip_kernel_size,
        )
        scale = torch.tensor(fit["scale"], device=device, dtype=torch.float32)
        translation = fit["translation"].to(device=device, dtype=torch.float32)
        info.update(fit_iou=fit["iou"], fit_iou_init=fit["iou_init"], fit_steps=fit["steps"])
    info.update(yaw=float(best["yaw"]), pitch=float(best["pitch"]))

    gs_dict = make_gs_dict(local, rot_tot, scale, translation, center_local=center_local)
    info.update(
        scale=float(scale.item()),
        translation=[float(x) for x in translation.reshape(3).tolist()],
        center_local=[float(x) for x in center_local.reshape(3).tolist()],
    )
    return gs_dict, info
