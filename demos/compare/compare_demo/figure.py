#
# For licensing see accompanying LICENSE file.
# Copyright (C) 2026 Apple Inc. All Rights Reserved.
#
"""Figure renders: "Render current view" -> one transparent RGBA PNG per slot, from the viewer's camera;
"Render 360 video" -> one MP4 per slot, orbiting that camera about the up axis through the orbit target.

Rendering reads a session *directory* (``gs/<slot>__<mode>.pt``) plus a frozen record of the camera and
of every slot's state, so the app's ``/render`` / ``/render-video`` and the offline
``render_compare_session.py`` (which replays the records in session.json) share one code path and need no model.

Camera conventions:
    - three.js (viewer): world y-up; camera looks down its local -z, local +y is up (OpenGL).
    - LiTo world: z-up; the splats are shown under ``rotation.x = -pi/2``, i.e.
      ``X_three = Rx(-90) X_lito`` and ``X_lito = Rx(+90) X_three``.
    - Renderer (`plibs.gs_utils.render_3dgs_gsplat`): OpenCV ``H_c2w`` (x right, y down, z forward).

    H_c2w_lito = Rx(+90) @ matrixWorld_three @ diag(1, -1, -1, 1)

Manual rotation / scale / translation is applied to the camera, not to the gaussians (see `rotated_camera`): that
stays exact for view-dependent SH (LiTo is degree 3), which a gaussian-side rotation would also have
to rotate.
"""

import json
import math
import os
import re
import typing as T

import numpy as np
from PIL import Image

import torch

from compare_demo import alignment

#: X_lito = R_THREE_TO_LITO @ X_three (inverse of the viewer's rotation.x = -pi/2).
R_THREE_TO_LITO = torch.tensor([[1.0, 0.0, 0.0], [0.0, 0.0, -1.0], [0.0, 1.0, 0.0]])
#: OpenGL camera axes (x right, y up, z back) -> OpenCV (x right, y down, z forward).
GL_TO_CV = torch.diag(torch.tensor([1.0, -1.0, -1.0, 1.0]))


def viewer_camera_to_H_c2w(matrix_world: T.Sequence[float]) -> torch.Tensor:
    """three.js ``camera.matrixWorld.elements`` (column-major 16) -> OpenCV ``H_c2w`` in LiTo world.

    Args:
        matrix_world:
            16 floats, column-major, as ``Matrix4.elements``.

    Returns:
        (4, 4) ``H_c2w``.
    """
    m = torch.tensor([float(v) for v in matrix_world]).reshape(4, 4).t()  # (4, 4), row-major
    to_lito = torch.eye(4)
    to_lito[:3, :3] = R_THREE_TO_LITO
    return to_lito @ m @ GL_TO_CV


def intrinsic_from_fov_v(fov_v_deg: float, zoom: float, width: int, height: int) -> torch.Tensor:
    """Pinhole intrinsic of a three.js ``PerspectiveCamera`` (vertical FoV, ``zoom``) at ``(w, h)``.

    Returns:
        (3, 3), square pixels, principal point at the center.
    """
    focal = 0.5 * height / math.tan(math.radians(fov_v_deg) / 2.0) * float(zoom)
    return torch.tensor([[focal, 0.0, width / 2.0], [0.0, focal, height / 2.0], [0.0, 0.0, 1.0]])


def rotated_camera(
    H_c2w: torch.Tensor,  # (4, 4)
    rotation: T.Dict[str, float],
    pivot: T.Sequence[float],
    scale: float = 1.0,
    translation: T.Sequence[float] = (0.0, 0.0, 0.0),
) -> torch.Tensor:
    """The camera that sees ``X`` the way ``H_c2w`` sees ``s R_user (X - p) + p + t``.

    Seen from camera center ``c`` and rotation ``R_c``, the manually transformed point projects like
    ``X`` does from a rigid camera with rotation ``R_user^T R_c`` and center
    ``p + R_user^T (c - t - p) / s``: in that camera's frame the coordinates are the original ones
    divided by ``s``, and a pinhole projection (and gsplat's pixel-space filter) is invariant to that.
    For ``s = 1, t = 0`` this is ``T_user^-1 @ H_c2w``.

    Args:
        H_c2w:
            (4, 4), OpenCV camera-to-world.
        rotation:
            ``{yaw, pitch, roll}`` degrees (`alignment.user_rotation_matrix`).
        pivot:
            (3,), Rotation / scale center in world coordinates.
        scale:
            float, Manual uniform scale ``s`` > 0.
        translation:
            (3,), Manual translation ``t`` in world coordinates (applied after rotation / scale).

    Returns:
        (4, 4), still a rigid camera-to-world.
    """
    assert scale > 0, f"{scale=}"
    R = alignment.user_rotation_matrix(**rotation)  # (3, 3)
    p = torch.tensor([float(x) for x in pivot])  # (3,)
    H_c2w = H_c2w.float()
    out = torch.eye(4)
    out[:3, :3] = R.t() @ H_c2w[:3, :3]
    t = torch.tensor([float(x) for x in translation])  # (3,)
    out[:3, 3] = p + R.t() @ (H_c2w[:3, 3] - t - p) / float(scale)
    return out


def render_rgba(
    gs_dict: T.Dict[str, torch.Tensor],
    H_c2w: torch.Tensor,  # (4, 4)
    intrinsic: torch.Tensor,  # (3, 3)
    width: int,
    height: int,
    device: torch.device,
    mip_kernel_size: float = 0.1,
) -> np.ndarray:
    """Render gaussians to a straight-alpha RGBA image.

    Args:
        gs_dict:
            dict, This package's convention (``rgb_sh`` SH coefficients, any degree).
        H_c2w / intrinsic:
            OpenCV camera, intrinsic at ``(width, height)``.
        mip_kernel_size:
            float, 0.1 matches the SPZ's ``antialiased=True`` and the tokenizer configs.

    Returns:
        (h, w, 4rgba) uint8, straight (un-premultiplied) RGB.
    """
    from plibs import gs_utils

    n = int(gs_dict["xyz_w"].shape[0])
    rgb_sh = gs_dict["rgb_sh"].reshape(n, -1, 3).to(device)  # (n, (sh+1)^2, 3)
    sh_degree = int(round(math.sqrt(rgb_sh.shape[1]))) - 1
    if sh_degree == 0:
        # The wrapper forwards degree-0 input to gsplat as plain colors (no SH evaluation).
        rgb_sh = alignment.SH_C0 * rgb_sh + 0.5
    with torch.no_grad(), torch.cuda.device(device):
        out = gs_utils.render_3dgs_gsplat(
            H_c2w=H_c2w.to(device=device, dtype=torch.float32),
            intrinsic=intrinsic.to(device=device, dtype=torch.float32),
            width_px=int(width),
            height_px=int(height),
            sh_degree=sh_degree,
            xyz_w=gs_dict["xyz_w"].to(device),  # (n, 3)
            scaling=gs_dict["scaling"].to(device),  # (n, 3)
            quaternion=gs_dict["quaternion"].to(device),  # (n, 4wxyz)
            opacity=gs_dict["opacity"].to(device),  # (n, 1)
            rgb_sh=rgb_sh,
            mip_kernel_size=mip_kernel_size,
        )
    alpha = out["alpha"].float().clamp(0, 1).cpu()  # (h, w, 1)
    premul = out["premultiplied_rgb"].float().clamp(0, 1).cpu()  # (h, w, 3)
    rgb = torch.where(alpha > 1e-4, premul / alpha.clamp_min(1e-4), torch.zeros_like(premul)).clamp(0, 1)
    rgba = torch.cat([rgb, alpha], dim=-1)  # (h, w, 4)
    return (rgba.numpy() * 255.0).round().astype(np.uint8)


def _slug(text: str) -> str:
    return re.sub(r"[^A-Za-z0-9._-]+", "-", str(text)).strip("-")[:60] or "slot"


def snapshot_camera(matrix_world: T.Sequence[float], fov_v_deg: float, zoom: float) -> T.Dict[str, T.Any]:
    """The viewer's current camera as a render camera: OpenCV ``H_c2w`` (LiTo world) + three.js lens.

    Returns:
        ``{H_c2w (4, 4) list, fov_v_deg, zoom, three_matrix_world}`` (the last so the viewer can restore it).
    """
    if len(matrix_world) != 16:
        raise ValueError(f"matrix_world needs 16 values, got {len(matrix_world)}")
    return dict(
        H_c2w=viewer_camera_to_H_c2w(matrix_world).tolist(),
        fov_v_deg=float(fov_v_deg),
        zoom=float(zoom),
        three_matrix_world=[float(v) for v in matrix_world],
    )


def slot_render_states(session_json: T.Dict[str, T.Any]) -> T.Dict[str, T.Dict[str, T.Any]]:
    """What each generated slot looks like right now, i.e. everything `render_snapshot` needs.

    Frozen into every render record, so a later offline re-render reproduces that snapshot even after
    the panels were changed.

    Returns:
        slot_id -> ``{display_name, align_mode, normalize, pivot, rotation, manual_scale, manual_translation}``.
    """
    return {
        sid: dict(
            display_name=d.get("display_name", sid),
            align_mode=d["view"]["align_mode"],
            normalize=d["view"]["normalize"],
            pivot=d["view"]["pivot"],
            rotation=d["rotation"],
            manual_scale=float(d.get("manual_scale", 1.0)),
            manual_translation=list(d.get("manual_translation", [0.0, 0.0, 0.0])),
        )
        for sid, d in session_json["slots"].items()
        if d.get("view")
    }


def render_snapshot(
    session_dir: str,
    camera: T.Dict[str, T.Any],
    slot_states: T.Dict[str, T.Dict[str, T.Any]],
    width: int,
    height: int,
    out_rel_dir: str,
    devices: T.Optional[T.Dict[str, torch.device]] = None,
    default_device: T.Optional[torch.device] = None,
) -> T.List[T.Dict[str, T.Any]]:
    """Render every slot from one camera to ``<session>/<out_rel_dir>/<slot>_<name>.png``.

    Each slot is rendered as ``slot_states`` describes it: its alignment mode (the saved
    ``gs/<slot>__<mode>.pt``), normalization, and manual rotation / scale about the pivot + translation.

    Args:
        session_dir:
            str, A session directory (see `compare_demo.session`).
        camera:
            dict, `snapshot_camera` output.
        slot_states:
            dict, `slot_render_states` output (possibly a subset).
        width / height:
            int, Render size. The camera's vertical FoV is kept, so match the viewer's aspect for WYSIWYG.
        out_rel_dir:
            str, Output folder, relative to ``session_dir``.
        devices:
            dict of slot_id -> device, or None to use ``default_device`` for every slot.
        default_device:
            torch.device, Fallback; defaults to ``cuda:0``.

    Returns:
        list of ``{slot_id, display_name, path}`` (path relative to ``session_dir``).
    """
    default_device = default_device or torch.device("cuda:0")
    os.makedirs(os.path.join(session_dir, out_rel_dir), exist_ok=True)
    intrinsic = intrinsic_from_fov_v(camera["fov_v_deg"], camera.get("zoom", 1.0), width, height)
    outputs: T.List[T.Dict[str, T.Any]] = []
    for sid, st in slot_states.items():
        gs_dict = torch.load(os.path.join(session_dir, "gs", f"{sid}__{st['align_mode']}.pt"))
        gs_dict, _ = alignment.normalize_gs_dict(gs_dict, st["normalize"])
        H_c2w = rotated_camera(
            H_c2w=torch.tensor(camera["H_c2w"]),
            rotation=st["rotation"],
            pivot=st["pivot"],
            scale=st["manual_scale"],
            translation=st["manual_translation"],
        )
        rgba = render_rgba(gs_dict, H_c2w, intrinsic, width, height, (devices or {}).get(sid, default_device))
        rel = os.path.join(out_rel_dir, f"{sid}_{_slug(st['display_name'])}.png")
        Image.fromarray(rgba, mode="RGBA").save(os.path.join(session_dir, rel))
        outputs.append(dict(slot_id=sid, display_name=st["display_name"], path=rel))
    return outputs


def orbit_cameras(
    H_c2w: torch.Tensor,  # (4, 4)
    center: T.Sequence[float],
    num_frames: int,
    clockwise: bool = False,
) -> torch.Tensor:
    """One full turn of ``H_c2w`` about the LiTo up axis (z) through ``center``, what OrbitControls does.

    Frame ``k`` is ``[Rz(a_k), c - Rz(a_k) c; 0, 1] @ H_c2w`` with ``a_k = +-2 pi k / num_frames``: distance
    to ``center`` and elevation are kept, and the last frame stops one step short of the first, so the
    video loops seamlessly. ``clockwise`` is seen from above (+z); the object then appears to turn the
    other way.

    Args:
        H_c2w:
            (4, 4), OpenCV camera-to-world, frame 0.
        center:
            (3,), Orbit center in LiTo world coordinates (the viewer's orbit target).
        num_frames:
            int, Frames per turn.
        clockwise:
            bool, Orbit direction seen from +z.

    Returns:
        (num_frames, 4, 4), camera-to-world per frame.
    """
    assert num_frames >= 1, f"{num_frames=}"
    sign = -1.0 if clockwise else 1.0
    a = sign * 2.0 * math.pi * torch.arange(num_frames, dtype=torch.float32) / num_frames  # (f,)
    cos, sin = torch.cos(a), torch.sin(a)
    orbit = torch.eye(4).repeat(num_frames, 1, 1)  # (f, 4, 4)
    orbit[:, 0, 0], orbit[:, 0, 1], orbit[:, 1, 0], orbit[:, 1, 1] = cos, -sin, sin, cos
    c = torch.tensor([float(x) for x in center])  # (3,)
    orbit[:, :3, 3] = c - orbit[:, :3, :3] @ c  # (f, 3)
    return orbit @ H_c2w.float()


def snapshot_orbit(
    matrix_world: T.Sequence[float],
    fov_v_deg: float,
    zoom: float,
    target: T.Sequence[float],
) -> T.Dict[str, T.Any]:
    """`snapshot_camera` + the viewer's orbit target, the center of a 360 video.

    Args:
        target:
            (3,), ``OrbitControls.target`` in three.js world coordinates.

    Returns:
        `snapshot_camera` output + ``{center (3,) LiTo world, three_target}``.
    """
    if len(target) != 3:
        raise ValueError(f"target needs 3 values, got {len(target)}")
    camera = snapshot_camera(matrix_world, fov_v_deg, zoom)
    three_target = [float(v) for v in target]
    camera.update(center=(R_THREE_TO_LITO @ torch.tensor(three_target)).tolist(), three_target=three_target)
    return camera


def _composite_on(rgba: np.ndarray, background: T.Sequence[int]) -> np.ndarray:
    """(h, w, 4rgba) straight-alpha uint8 over a solid color -> (h, w, 3) uint8, padded to even size (yuv420p)."""
    alpha = rgba[..., 3:].astype(np.float32) / 255.0  # (h, w, 1)
    bg = np.asarray(background, dtype=np.float32)  # (3,)
    rgb = rgba[..., :3].astype(np.float32) * alpha + bg * (1.0 - alpha)  # (h, w, 3)
    h, w = rgb.shape[:2]
    out = np.empty((h + h % 2, w + w % 2, 3), dtype=np.float32)
    out[:] = bg
    out[:h, :w] = rgb
    return out.round().astype(np.uint8)


def render_orbit_video(
    session_dir: str,
    camera: T.Dict[str, T.Any],
    slot_states: T.Dict[str, T.Dict[str, T.Any]],
    width: int,
    height: int,
    num_frames: int,
    fps: float,
    out_rel_dir: str,
    clockwise: bool = False,
    background: T.Sequence[int] = (255, 255, 255),
    devices: T.Optional[T.Dict[str, torch.device]] = None,
    default_device: T.Optional[torch.device] = None,
) -> T.List[T.Dict[str, T.Any]]:
    """Render every slot along one orbit (`orbit_cameras`) to ``<session>/<out_rel_dir>/<slot>_<name>.mp4``.

    Same per-slot state handling as `render_snapshot`; the orbit is in world space and each slot's manual
    transform is then applied to every frame's camera, i.e. exactly what orbiting the synced viewer shows.
    H.264 has no alpha, so frames are composited over ``background`` (odd sizes are padded by 1 px).

    Args:
        camera:
            dict, `snapshot_orbit` output (frame 0 + orbit center).
        num_frames / fps:
            int / float, Frames per turn and playback rate (duration = num_frames / fps).
        clockwise:
            bool, Orbit direction seen from above.
        background:
            (3,) uint8, Solid background color.

    Returns:
        list of ``{slot_id, display_name, path}`` (path relative to ``session_dir``).
    """
    import imageio.v2 as imageio

    default_device = default_device or torch.device("cuda:0")
    os.makedirs(os.path.join(session_dir, out_rel_dir), exist_ok=True)
    intrinsic = intrinsic_from_fov_v(camera["fov_v_deg"], camera.get("zoom", 1.0), width, height)
    orbit = orbit_cameras(torch.tensor(camera["H_c2w"]), camera["center"], num_frames, clockwise)  # (f, 4, 4)
    outputs: T.List[T.Dict[str, T.Any]] = []
    for sid, st in slot_states.items():
        gs_dict = torch.load(os.path.join(session_dir, "gs", f"{sid}__{st['align_mode']}.pt"))
        gs_dict, _ = alignment.normalize_gs_dict(gs_dict, st["normalize"])
        device = (devices or {}).get(sid, default_device)
        gs_dict = {k: v.to(device) for k, v in gs_dict.items()}  # once, not per frame
        rel = os.path.join(out_rel_dir, f"{sid}_{_slug(st['display_name'])}.mp4")
        writer = imageio.get_writer(
            os.path.join(session_dir, rel),
            fps=float(fps),
            codec="libx264",
            quality=9,  # 0-10
            pixelformat="yuv420p",  # plays in every browser
            macro_block_size=1,  # sizes are made even by `_composite_on`; never let imageio resize
        )
        try:
            for H_c2w in orbit:
                H_c2w = rotated_camera(
                    H_c2w=H_c2w,
                    rotation=st["rotation"],
                    pivot=st["pivot"],
                    scale=st["manual_scale"],
                    translation=st["manual_translation"],
                )
                rgba = render_rgba(gs_dict, H_c2w, intrinsic, width, height, device)  # (h, w, 4)
                writer.append_data(_composite_on(rgba, background))
        finally:
            writer.close()
        outputs.append(dict(slot_id=sid, display_name=st["display_name"], path=rel))
    return outputs


def rerender_videos(
    session_dir: str,
    width: T.Optional[int] = None,
    height: T.Optional[int] = None,
    video_ids: T.Optional[T.Sequence[str]] = None,
    out_subdir: str = "videos_rerender",
    default_device: T.Optional[torch.device] = None,
) -> T.List[T.Dict[str, T.Any]]:
    """`rerender_session` for the 360 videos (session.json ``videos``), same frames / fps / background.

    Returns:
        list of ``{video_id, slot_id, display_name, path}``.
    """
    with open(os.path.join(session_dir, "session.json")) as f:
        records = json.load(f).get("videos", [])
    if video_ids is not None:
        missing = set(video_ids) - {r["video_id"] for r in records}
        if missing:
            raise KeyError(f"unknown video ids {sorted(missing)}")
        records = [r for r in records if r["video_id"] in video_ids]
    outputs: T.List[T.Dict[str, T.Any]] = []
    for r in records:
        for o in render_orbit_video(
            session_dir=session_dir,
            camera=r["camera"],
            slot_states=r["slots"],
            width=int(width or r["width"]),
            height=int(height or r["height"]),
            num_frames=int(r["num_frames"]),
            fps=float(r["fps"]),
            out_rel_dir=os.path.join(out_subdir, r["folder"]),
            clockwise=bool(r["clockwise"]),
            background=r["background"],
            default_device=default_device,
        ):
            outputs.append(dict(video_id=r["video_id"], **o))
    return outputs


def rerender_session(
    session_dir: str,
    width: T.Optional[int] = None,
    height: T.Optional[int] = None,
    render_ids: T.Optional[T.Sequence[str]] = None,
    out_subdir: str = "renders_rerender",
    default_device: T.Optional[torch.device] = None,
) -> T.List[T.Dict[str, T.Any]]:
    """Re-render recorded snapshots (session.json ``renders``) offline, e.g. at a higher resolution.

    Args:
        session_dir:
            str, A session directory.
        width / height:
            int or None, Render size; None keeps each snapshot's own size.
        render_ids:
            list of str or None, Which snapshots; None = all.
        out_subdir:
            str, Output root under the session; each snapshot keeps its folder name below it.
        default_device:
            torch.device, Where to render; defaults to ``cuda:0``.

    Returns:
        list of ``{render_id, slot_id, display_name, path}``.
    """
    with open(os.path.join(session_dir, "session.json")) as f:
        records = json.load(f).get("renders", [])
    if render_ids is not None:
        missing = set(render_ids) - {r["render_id"] for r in records}
        if missing:
            raise KeyError(f"unknown render ids {sorted(missing)}")
        records = [r for r in records if r["render_id"] in render_ids]
    outputs: T.List[T.Dict[str, T.Any]] = []
    for r in records:
        for o in render_snapshot(
            session_dir=session_dir,
            camera=r["camera"],
            slot_states=r["slots"],
            width=int(width or r["width"]),
            height=int(height or r["height"]),
            out_rel_dir=os.path.join(out_subdir, r["folder"]),
            default_device=default_device,
        ):
            outputs.append(dict(render_id=r["render_id"], **o))
    return outputs
