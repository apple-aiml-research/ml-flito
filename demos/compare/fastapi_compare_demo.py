#!/usr/bin/env python
#
# For licensing see accompanying LICENSE file.
# Copyright (C) 2026 Apple Inc. All Rights Reserved.
#
"""
FastAPI demo comparing LiTo / FLiTo checkpoints with SAM 3D Objects, TRELLIS and MDT-dist in one synced
splat viewer.

Every ``--checkpoint_url`` entry becomes one slot ("a", "b", ...) on its own device, as in
``demos/flito/fastapi_flito_demo.py``; the baselines are reserved entries (see `compare_demo.slots`).
Baseline outputs are placed in LiTo's frame by a per-slot alignment mode, optionally normalized, and
saved per session under ``results/compare_sessions/`` (see `compare_demo.session`). Setup and
checkpoints: ``demos/compare/README.md``.

Usage (at repo root, CUDA only):
    pixi run python demos/compare/fastapi_compare_demo.py \
        --checkpoint_url https://huggingface.co/apple/FLiTo/resolve/v1.0/flito_1step.ckpt sam3d_distill mdt_dist \
        --device cuda:0 cuda:1 cuda:2

    # per-slot lists, '' = default; --multi_sampler only applies to LiTo slots; --align modes per family
    # (LiTo: none | fit, SAM3D: none | pose_rot | fit, MDT: none | search | search_fit)
    pixi run python demos/compare/fastapi_compare_demo.py \
        --checkpoint_url <ckpt_a> <ckpt_b> sam3d_distill mdt_dist \
        --device cuda:0 cuda:1 cuda:2 cuda:3 \
        --name 1-step 4-step '' '' \
        --align '' '' fit search_fit --normalize none

    # SAM3D slots are named by their recipe: sam3d | sam3d_distill (both stages distilled) |
    # sam3d_distill_ss (sparse structure only) | sam3d_distill_slat (appearance only), e.g.
    pixi run python demos/compare/fastapi_compare_demo.py \
        --checkpoint_url <ckpt> sam3d_distill sam3d_distill_ss --device cuda:0 cuda:1 cuda:1
"""

import argparse
import base64
import io
import json
import os
import sys

# Same process environment as fastapi_flito_demo.py, and set before numpy / torch are imported (that
# module sets them too, but it is imported after torch here, when OMP_NUM_THREADS no longer applies).
os.environ["PYTORCH_ENABLE_MPS_FALLBACK"] = "1"
os.environ["OMP_NUM_THREADS"] = "1"

import queue
import threading
import traceback
import typing as T

from compare_demo import alignment, figure, session, slots
from fastapi import FastAPI, File, Form, HTTPException, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, HTMLResponse, StreamingResponse
import numpy as np
from PIL import Image, ImageOps
import uvicorn

import torch

# Reuses the FLiTo demo (`demos/flito/fastapi_flito_demo.py`) for preprocessing and LiTo loading, and
# reaches into `third_party/` / `artifacts/` / `results/` at the repo root.
REPO_ROOT = os.path.normpath(os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", ".."))
FLITO_DEMO_DIR = os.path.join(REPO_ROOT, "demos", "flito")
if FLITO_DEMO_DIR not in sys.path:
    sys.path.insert(0, FLITO_DEMO_DIR)  # for `import fastapi_flito_demo`
DEFAULT_SESSION_ROOT = os.path.join(REPO_ROOT, "results", "compare_sessions")
DEFAULT_SAM3D_ROOT = os.path.join(REPO_ROOT, "third_party", "sam-3d-objects")
TEMPLATE_PATH = os.path.join(os.path.dirname(os.path.abspath(__file__)), "templates", "index_compare.html")

#: A mask pixel counts as foreground above this (the LiTo crop's own threshold).
MASK_TH_ALPHA = 0.8
#: Longest side of the masked-upload preview sent back by /preprocess. The page shows a thumbnail;
#: a full-resolution PNG was ~4 s to encode and ~14 MB to send for a 4096x2160 upload.
PREVIEW_MAX_SIDE = 768

# Filled in by `setup` (the __main__ block, or a test).
SLOTS: T.Dict[str, slots.CompareSlot] = {}
STORE: T.Optional[session.SessionStore] = None
CAMERA: T.Optional[alignment.CondCamera] = None
SETTINGS: T.Dict[str, T.Any] = dict(normalize="none", img_resolution=518)

app = FastAPI(title="LiTo comparison demo")
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


# ============================================================================
# Conditioning images
# ============================================================================


def build_cond_full_rgba(
    image: Image.Image,
    mask_image: T.Optional[Image.Image],
    remove_bg: bool,
    alpha_power: float = 1.0,
    alpha_sharpness: float = 1.0,
    rotation_mask_fusion: str = "min",
    decontaminate: bool = False,
) -> T.Tuple[np.ndarray, str]:
    """One upload -> straight RGB + mask as alpha at upload resolution.

    Mask priority: an uploaded mask, else the image's own non-trivial alpha, else rembg
    (`fastapi_flito_demo.rembg_alpha`, ``bria-rmbg``). Every slot conditions on this one mask.

    Args:
        image:
            PIL.Image, EXIF-transposed upload.
        mask_image:
            PIL.Image or None, Optional mask (its alpha channel if it has one, else luminance).
        remove_bg:
            bool, Allow the rembg fallback.
        alpha_power, alpha_sharpness, rotation_mask_fusion:
            Forwarded to `fastapi_flito_demo.rembg_alpha`; only affect the rembg mask.
        decontaminate:
            bool, Re-estimate edge colors (`fastapi_flito_demo.decontaminate_rgb`) when the RGB is the raw
            photo, i.e. for an uploaded or rembg mask. Skipped for the image's own alpha, whose colors
            were authored with it.

    Returns:
        ``(rgba (h, w, 4rgba) uint8, mask_source)``.

    Raises:
        ValueError: No mask could be obtained, or it is empty.
    """
    import fastapi_flito_demo as lito_demo

    rgb = np.array(image.convert("RGB"))  # (h, w, 3) uint8
    raw_photo = True  # rgb still has the background mixed into soft edges
    if mask_image is not None:
        mask_image = ImageOps.exif_transpose(mask_image)
        if mask_image.size != image.size:
            raise ValueError(f"mask size {mask_image.size} != image size {image.size}")
        m = np.array(mask_image)
        alpha = m[..., -1] if (m.ndim == 3 and mask_image.mode in ("RGBA", "LA")) else np.array(mask_image.convert("L"))
        source = "uploaded mask"
    elif image.mode in ("RGBA", "LA") and not bool((np.array(image.convert("RGBA"))[..., 3] == 255).all()):
        alpha = np.array(image.convert("RGBA"))[..., 3]  # (h, w) uint8
        source = "image alpha"
        raw_photo = False
    elif remove_bg:
        a = lito_demo.rembg_alpha(
            img=image.convert("RGB"),
            alpha_power=alpha_power,
            alpha_sharpness=alpha_sharpness,
            rotation_mask_fusion=rotation_mask_fusion,
        )  # (h, w) [0, 1]
        alpha = np.round(a * 255.0).astype(np.uint8)  # (h, w) uint8
        source = f"rembg ({lito_demo.rembg_model_name}, fusion={rotation_mask_fusion}, power={alpha_power:g}, sharpness={alpha_sharpness:g})"
    else:
        raise ValueError("the image has no alpha, no mask was uploaded, and background removal is off")
    if not bool((alpha > MASK_TH_ALPHA * 255).any()):
        raise ValueError(f"the mask ({source}) is empty — there is no foreground to reconstruct")
    if decontaminate and raw_photo:
        rgb = lito_demo.decontaminate_rgb(rgb=rgb, alpha=alpha / 255.0)  # (h, w, 3) uint8 straight
        source += ", decontaminated"
    return np.concatenate([rgb, alpha.astype(np.uint8)[..., None]], axis=-1), source


def build_cond_lito_rgba(
    cond_full_rgba: np.ndarray,
    keep_optical_axis: bool,
    fill_ratio: float,
    img_resolution: int,
) -> torch.Tensor:
    """LiTo's crop of the masked upload, via the LiTo demo's own `preprocess_image` (same crop).

    Args:
        cond_full_rgba:
            (h, w, 4rgba) uint8, straight RGB + mask.

    Returns:
        (r, r, 4rgba) [0, 1] float, straight RGB.
    """
    import fastapi_flito_demo as lito_demo

    # The mask is final here. remove_bg=True makes preprocess_image use its alpha as-is; a fully opaque
    # mask would instead trigger a fresh rembg pass there, so pass remove_bg=False (alpha 1 everywhere).
    has_transparency = bool((cond_full_rgba[..., 3] < 255).any())
    img_dict = lito_demo.preprocess_image(
        Image.fromarray(cond_full_rgba),  # (h, w, 4rgba) uint8 straight
        crop=True,
        remove_bg=has_transparency,
        fill_ratio=fill_ratio,
        keep_optical_axis=keep_optical_axis,
        img_resolution=img_resolution,
    )
    return img_dict["rgba"]  # (r, r, 4rgba) [0, 1]


def lito_input(sess: session.CompareSession, slot: slots.CompareSlot) -> torch.Tensor:
    """The conditioning image ``slot`` samples from.

    The session keeps one LiTo crop at ``--img_resolution``: the alignment fit target and the camera's
    pixel grid. A LiTo checkpoint trained at another resolution (the 1B model: 1036) samples from the
    same crop rebuilt at its own, cached on the session. Baselines get the session's crop (unused).

    Args:
        sess:
            The upload's session.
        slot:
            Any slot.

    Returns:
        (r, r, 4rgba) [0, 1] float, straight RGB; r is the slot's conditioning resolution.
    """
    if slot.family != alignment.FAMILY_LITO or slot.handle.cond_px == sess.cond_lito_rgba.shape[0]:
        return sess.cond_lito_rgba
    px = slot.handle.cond_px
    if px not in sess.cond_lito_rgba_by_px:
        sess.cond_lito_rgba_by_px[px] = build_cond_lito_rgba(
            sess.cond_full_rgba,
            keep_optical_axis=sess.preprocess["keep_optical_axis"],
            fill_ratio=sess.preprocess["fill_ratio"],
            img_resolution=px,
        )
    return sess.cond_lito_rgba_by_px[px]


def _png_base64(array_uint8: np.ndarray, max_side: T.Optional[int] = None) -> str:
    """PNG-encode ``(h, w, c)`` uint8 as base64, optionally downscaled so its longest side <= ``max_side``."""
    image = Image.fromarray(array_uint8)
    if max_side is not None and max(image.size) > max_side:
        image.thumbnail((max_side, max_side), Image.Resampling.LANCZOS)
    buffer = io.BytesIO()
    image.save(buffer, format="PNG")
    return base64.b64encode(buffer.getvalue()).decode("utf-8")


# ============================================================================
# Generation
# ============================================================================


def generate_slots_with_progress(
    sess: session.CompareSession,
    slot_ids: T.List[str],
    params_by_slot: T.Dict[str, slots.RunParams],
    align_by_slot: T.Dict[str, str],
    normalize: str,
):
    """Run the session's upload through several slots concurrently, one thread per slot.

    Each slot: sample -> (baselines) align with its mode -> normalize -> ``.spz``. Every yielded
    update carries ``slot_id`` so the client can route it to the right panel.

    Args:
        sess:
            CompareSession.
        slot_ids:
            list of str, Slots to run.
        params_by_slot:
            dict of str -> RunParams.
        align_by_slot:
            dict of str -> str, Alignment mode per slot (missing = the slot's current default).
        normalize:
            str, One of `alignment.NORMALIZE_MODES`.
    """
    update_queue: "queue.Queue" = queue.Queue()
    sentinel = object()
    # Each LiTo slot at its own conditioning resolution; built here, before the threads start.
    lito_inputs = {sid: lito_input(sess, SLOTS[sid]) for sid in slot_ids}

    def worker(sid: str):
        slot = SLOTS[sid]
        try:
            update_queue.put(dict(type="progress", slot_id=sid, step="sampling"))
            result = slots.generate(
                slot=slot,
                cond_full_rgba=sess.cond_full_rgba,
                cond_lito_rgba=lito_inputs[sid],
                params=params_by_slot.get(sid, slots.RunParams()),
            )
            sess.set_generation(slot, result, normalize)
            update_queue.put(dict(type="progress", slot_id=sid, step="aligning", time=result["time"]))
            view = sess.view_asset(slot, align_by_slot.get(sid) or slot.align_mode, normalize)
            update_queue.put(
                dict(type="complete", slot_id=sid, gen_time=result["time"], params=result["params"], **view)
            )
        except Exception as e:  # noqa: BLE001 - reported per slot
            traceback.print_exc()
            sess.clear_generation(slot)
            update_queue.put(dict(type="error", slot_id=sid, message=f"{type(e).__name__}: {e}"))
        finally:
            update_queue.put(sentinel)

    threads = [threading.Thread(target=worker, args=(sid,), daemon=True) for sid in slot_ids]
    for t in threads:
        t.start()
    remaining = len(threads)
    while remaining > 0:
        update = update_queue.get()
        if update is sentinel:
            remaining -= 1
            continue
        yield update


def _sse(events: T.Iterable[T.Dict[str, T.Any]]):
    for event in events:
        yield f"data: {json.dumps(event)}\n\n"


def _sse_error(message: str) -> StreamingResponse:
    return StreamingResponse(_sse([dict(type="error", message=message)]), media_type="text/event-stream")


# ============================================================================
# API Endpoints
# ============================================================================


@app.get("/", response_class=HTMLResponse)
def index():
    """Serve the page (read fresh on each request for hot-reload)."""
    if not os.path.exists(TEMPLATE_PATH):
        return "<p>LiTo comparison demo: the UI is not built yet. The API is up; see <code>/config</code>.</p>"
    with open(TEMPLATE_PATH, "r") as f:
        return f.read()


@app.get("/config")
def config():
    """Loaded slots (in column order), alignment modes, the conditioning camera, defaults."""
    return dict(
        slots=[s.to_json() for s in SLOTS.values()],
        normalize=SETTINGS["normalize"],
        normalize_modes=list(alignment.NORMALIZE_MODES),
        camera=CAMERA.to_json(),
        img_resolution=SETTINGS["img_resolution"],
    )


@app.post("/preprocess")
async def preprocess_endpoint(
    image: UploadFile = File(...),
    mask: T.Optional[UploadFile] = File(None),
    remove_bg: str = Form("true"),
    keep_optical_axis: str = Form("true"),
    fill_ratio: float = Form(0.8),
    alpha_power: float = Form(1.0),
    alpha_sharpness: float = Form(1.0),
    rotation_mask_fusion: str = Form("min"),
    decontaminate: str = Form("false"),
):
    """Build both conditioning images for an upload and open a session."""
    pil_image = ImageOps.exif_transpose(Image.open(io.BytesIO(await image.read())))
    pil_mask = Image.open(io.BytesIO(await mask.read())) if mask is not None else None
    keep_axis = keep_optical_axis.lower() == "true"
    decontaminate_bool = decontaminate.lower() == "true"
    try:
        cond_full_rgba, mask_source = build_cond_full_rgba(
            pil_image,
            pil_mask,
            remove_bg.lower() == "true",
            alpha_power=float(alpha_power),
            alpha_sharpness=float(alpha_sharpness),
            rotation_mask_fusion=rotation_mask_fusion,
            decontaminate=decontaminate_bool,
        )
        cond_lito_rgba = build_cond_lito_rgba(
            cond_full_rgba,
            keep_optical_axis=keep_axis,
            fill_ratio=float(fill_ratio),
            img_resolution=SETTINGS["img_resolution"],
        )
    except ValueError as e:
        raise HTTPException(status_code=400, detail=str(e)) from e

    sess = STORE.create(
        camera=CAMERA,
        input_image=pil_image,
        cond_full_rgba=cond_full_rgba,
        cond_lito_rgba=cond_lito_rgba,
        preprocess=dict(
            mask_source=mask_source,
            keep_optical_axis=keep_axis,
            fill_ratio=float(fill_ratio),
            img_resolution=SETTINGS["img_resolution"],
            alpha_power=float(alpha_power),
            alpha_sharpness=float(alpha_sharpness),
            rotation_mask_fusion=rotation_mask_fusion,
            decontaminate=decontaminate_bool,
        ),
    )
    return dict(
        session_id=sess.session_id,
        mask_source=mask_source,
        cond_lito_base64=_png_base64((cond_lito_rgba.numpy() * 255).round().astype(np.uint8)),
        cond_full_base64=_png_base64(cond_full_rgba, max_side=PREVIEW_MAX_SIDE),
    )


@app.post("/generate-stream")
def generate_stream(
    session_id: str = Form(...),
    slot_ids: str = Form(...),
    params_by_slot: str = Form("{}"),
    align_by_slot: str = Form("{}"),
    normalize: T.Optional[str] = Form(None),
):
    """Generate for the given slots (SSE).

    ``slot_ids`` is comma-separated; ``params_by_slot`` maps slot -> `slots.RunParams` fields;
    ``align_by_slot`` maps slot -> alignment mode. Every event carries ``slot_id``.
    """
    try:
        sess = STORE.get(session_id)
    except KeyError as e:
        return _sse_error(str(e))
    requested = [s.strip() for s in slot_ids.split(",") if s.strip()]
    unknown = [s for s in requested if s not in SLOTS]
    if unknown:
        return _sse_error(f"unknown slot ids: {unknown}")
    normalize = normalize or SETTINGS["normalize"]
    if normalize not in alignment.NORMALIZE_MODES:
        return _sse_error(f"normalize must be one of {alignment.NORMALIZE_MODES}")
    try:
        params = {k: slots.RunParams.from_json(v) for k, v in json.loads(params_by_slot).items()}
        aligns = dict(json.loads(align_by_slot))
    except (json.JSONDecodeError, ValueError, TypeError, AttributeError) as e:
        return _sse_error(f"malformed per-slot settings: {e}")
    bad = {s: m for s, m in aligns.items() if s in SLOTS and m and m not in alignment.ALIGN_MODES[SLOTS[s].family]}
    if bad:
        return _sse_error(f"invalid align modes: {bad}")

    return StreamingResponse(
        _sse(generate_slots_with_progress(sess, requested, params, aligns, normalize)),
        media_type="text/event-stream",
        headers={"Cache-Control": "no-cache", "Connection": "keep-alive"},
    )


@app.post("/align")
def align_endpoint(
    session_id: str = Form(...),
    slot_id: str = Form(...),
    align_mode: str = Form(...),
    normalize: str = Form(...),
):
    """Re-place an already generated slot with another alignment mode / normalization (cached)."""
    try:
        sess = STORE.get(session_id)
        slot = SLOTS[slot_id]
        return sess.view_asset(slot, align_mode, normalize)
    except KeyError as e:
        raise HTTPException(status_code=404, detail=str(e)) from e
    except (ValueError, AssertionError) as e:
        raise HTTPException(status_code=400, detail=str(e)) from e


@app.post("/rotation")
def rotation_endpoint(
    session_id: str = Form(...),
    slot_id: str = Form(...),
    yaw: float = Form(0.0),
    pitch: float = Form(0.0),
    roll: float = Form(0.0),
    scale: float = Form(1.0),
    tx: float = Form(0.0),
    ty: float = Form(0.0),
    tz: float = Form(0.0),
):
    """Store a slot's manual rotation + uniform scale + translation (applied client-side for display;
    recorded for figure renders)."""
    try:
        return STORE.get(session_id).set_rotation(slot_id, yaw, pitch, roll, scale, (tx, ty, tz))
    except KeyError as e:
        raise HTTPException(status_code=404, detail=str(e)) from e
    except ValueError as e:
        raise HTTPException(status_code=400, detail=str(e)) from e


RENDER_LOCK = threading.Lock()


@app.post("/render")
def render_endpoint(
    session_id: str = Form(...),
    matrix_world: str = Form(...),
    fov_v_deg: float = Form(...),
    zoom: float = Form(1.0),
    width: int = Form(518),
    height: int = Form(518),
    name: str = Form(""),
):
    """Render the current view: every generated slot, from the viewer camera sent with the request.

    ``matrix_world`` is the synced three.js camera's ``matrixWorld.elements`` (JSON list of 16). Each
    slot renders on its own GPU exactly as its panel shows it (alignment, normalization, manual
    rotation / scale / translation) into ``renders/<rNN[_name]>/``, zipped alongside; the snapshot is
    logged in session.json for offline re-rendering.
    """
    import shutil

    if not (16 <= width <= 8192 and 16 <= height <= 8192):
        raise HTTPException(status_code=400, detail="width / height must be in [16, 8192]")
    try:
        sess = STORE.get(session_id)
        camera = figure.snapshot_camera(json.loads(matrix_world), fov_v_deg, zoom)
    except KeyError as e:
        raise HTTPException(status_code=404, detail=str(e)) from e
    except (ValueError, TypeError) as e:
        raise HTTPException(status_code=400, detail=str(e)) from e
    with RENDER_LOCK:
        try:
            record = sess.render_current_view(
                camera=camera,
                width=width,
                height=height,
                name=name.strip(),
                devices={sid: s.device for sid, s in SLOTS.items()},
            )
        except ValueError as e:
            raise HTTPException(status_code=400, detail=str(e)) from e
        folder = os.path.join(sess.dir, "renders", record["folder"])
        zip_path = shutil.make_archive(folder, "zip", folder)
    base = f"./sessions/{sess.session_id}/"
    return dict(
        record,
        files=[dict(f, url=base + f["path"]) for f in record["files"]],
        zip_url=base + os.path.relpath(zip_path, sess.dir),
        folder_path=folder,
    )


#: Upper bound on frames per 360 video (a turn at 30 fps is 12 s at this limit).
MAX_VIDEO_FRAMES = 360


@app.post("/render-video")
def render_video_endpoint(
    session_id: str = Form(...),
    matrix_world: str = Form(...),
    target: str = Form(...),
    fov_v_deg: float = Form(...),
    zoom: float = Form(1.0),
    width: int = Form(518),
    height: int = Form(518),
    num_frames: int = Form(120),
    fps: float = Form(30.0),
    clockwise: str = Form("false"),
    background: str = Form("#ffffff"),
    name: str = Form(""),
):
    """Render a 360 video: every generated slot, one full orbit of the synced viewer camera.

    The orbit starts at ``matrix_world`` and turns about the LiTo up axis through ``target`` (the viewer's
    orbit target, JSON list of 3, three.js world), keeping distance and elevation. One MP4 per slot
    under ``videos/<vNN[_name]>/`` (composited over ``background``, ``#rrggbb``), zipped alongside, and
    logged in session.json ``videos`` for offline re-rendering.
    """
    import shutil

    if not (16 <= width <= 4096 and 16 <= height <= 4096):
        raise HTTPException(status_code=400, detail="width / height must be in [16, 4096]")
    if not (2 <= num_frames <= MAX_VIDEO_FRAMES and 1 <= fps <= 120):
        raise HTTPException(status_code=400, detail=f"frames must be in [2, {MAX_VIDEO_FRAMES}], fps in [1, 120]")
    try:
        bg = background.strip().lstrip("#")
        if len(bg) != 6:
            raise ValueError(f"background must be #rrggbb, got {background!r}")
        bg_rgb = [int(bg[i : i + 2], 16) for i in (0, 2, 4)]
        sess = STORE.get(session_id)
        camera = figure.snapshot_orbit(json.loads(matrix_world), fov_v_deg, zoom, json.loads(target))
    except KeyError as e:
        raise HTTPException(status_code=404, detail=str(e)) from e
    except (ValueError, TypeError) as e:
        raise HTTPException(status_code=400, detail=str(e)) from e
    with RENDER_LOCK:
        try:
            record = sess.render_orbit_video(
                camera=camera,
                width=width,
                height=height,
                num_frames=num_frames,
                fps=fps,
                clockwise=clockwise.lower() == "true",
                background=bg_rgb,
                name=name.strip(),
                devices={sid: s.device for sid, s in SLOTS.items()},
            )
        except ValueError as e:
            raise HTTPException(status_code=400, detail=str(e)) from e
        folder = os.path.join(sess.dir, "videos", record["folder"])
        zip_path = shutil.make_archive(folder, "zip", folder)
    base = f"./sessions/{sess.session_id}/"
    return dict(
        record,
        files=[dict(f, url=base + f["path"]) for f in record["files"]],
        zip_url=base + os.path.relpath(zip_path, sess.dir),
        folder_path=folder,
    )


@app.get("/sessions/{session_id}/{path:path}")
def session_file(session_id: str, path: str):
    """Serve a file from a session directory (assets, conditioning images, session.json)."""
    root = os.path.realpath(os.path.join(STORE.root, session_id))
    file_path = os.path.realpath(os.path.join(root, path))
    if not file_path.startswith(root + os.sep) or not os.path.isfile(file_path):
        raise HTTPException(status_code=404, detail="File not found")
    return FileResponse(file_path, filename=os.path.basename(file_path))


@app.get("/health")
def health():
    return dict(
        status="healthy" if SLOTS else "starting",
        slots={sid: dict(family=s.family, device=str(s.device)) for sid, s in SLOTS.items()},
    )


# ============================================================================
# Setup
# ============================================================================


def _per_slot(parser: argparse.ArgumentParser, values: T.Optional[T.List[str]], n: int, flag: str):
    """A per-slot list flag -> ``n`` values with '' / 'none' as None (or all None when absent)."""
    if not values:
        return [None] * n
    if len(values) != n:
        parser.error(f"{flag} given {len(values)} value(s) but --checkpoint_url has {n}; one per slot ('' = default)")
    return [None if v in ("", "none") else v for v in values]


def warmup(image_resolution: int) -> None:
    """Run every slot once (concurrently) on a synthetic image, to compile / cache kernels."""
    yy, xx = np.mgrid[:image_resolution, :image_resolution] / image_resolution  # (r, r)
    disk = ((yy - 0.5) ** 2 + (xx - 0.5) ** 2) < 0.3**2  # (r, r)
    rgb = np.stack([xx, yy, 1 - xx], -1) * 255  # (r, r, 3)
    rgba = np.concatenate([rgb, disk[..., None] * 255.0], -1).astype(np.uint8)  # (r, r, 4)
    lito_px = {s.slot_id: s.handle.cond_px for s in SLOTS.values() if s.family == alignment.FAMILY_LITO}
    lito_rgba_by_px = {  # px -> (px, px, 4rgba) [0, 1]
        px: build_cond_lito_rgba(rgba, keep_optical_axis=True, fill_ratio=0.8, img_resolution=px)
        for px in {image_resolution, *lito_px.values()}
    }

    import fastapi_flito_demo as lito_demo

    # numba-JIT the foreground estimator now rather than on the first decontaminated /preprocess
    lito_demo.decontaminate_rgb(rgb=rgba[..., :3], alpha=rgba[..., 3] / 255.0)

    def run(slot: slots.CompareSlot):
        try:
            lito_rgba = lito_rgba_by_px[lito_px.get(slot.slot_id, image_resolution)]
            result = slots.generate(slot, rgba, lito_rgba, slots.RunParams())
            print(f"[Warmup:{slot.slot_id}] {slot.family} done in {result['time']:.1f}s")
        except Exception as e:  # noqa: BLE001 - a synthetic disk can legitimately decode empty
            print(f"[Warmup:{slot.slot_id}] {slot.family} raised {type(e).__name__}: {e}")

    threads = [threading.Thread(target=run, args=(s,)) for s in SLOTS.values()]
    for t in threads:
        t.start()
    for t in threads:
        t.join()


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="LiTo / FLiTo vs SAM 3D Objects, TRELLIS and MDT-dist")
    parser.add_argument("--port", type=int, default=7860)
    parser.add_argument(
        "--checkpoint_url",
        type=str,
        nargs="+",
        default=["https://huggingface.co/apple/FLiTo/resolve/v1.0/flito_1step.ckpt", "sam3d_distill", "mdt_dist"],
        help="One slot per entry: a LiTo / FLiTo checkpoint url or path; a SAM3D recipe name ('sam3d', "
        "'sam3d_distill' = both stages distilled, 'sam3d_distill_ss' = sparse structure only, "
        "'sam3d_distill_slat' = appearance only) with an optional ':<checkpoint_dir>'; or "
        "'mdt_dist[:<student_dir>]' (MDT-dist student) / 'trellis[:<teacher_dir>]' (released TRELLIS).",
    )
    parser.add_argument("--device", type=str, nargs="+", default=None, help="One CUDA device per slot.")
    parser.add_argument("--name", type=str, nargs="+", default=None, help="Column label per slot ('' = default).")
    parser.add_argument(
        "--multi_sampler",
        type=str,
        nargs="+",
        default=None,
        help="Per slot; for a LiToDiTMultiTrainer checkpoint that records several samplers, '' otherwise "
        "(see fastapi_flito_demo.py).",
    )
    parser.add_argument(
        "--align",
        type=str,
        nargs="+",
        default=None,
        help=f"Per slot default alignment mode ('' = family default). Modes: {alignment.ALIGN_MODES}.",
    )
    parser.add_argument("--normalize", type=str, default="none", choices=alignment.NORMALIZE_MODES)
    parser.add_argument("--cond_radius", type=float, default=2.5, help="Canonical cond camera distance.")
    parser.add_argument(
        "--cond_fov_deg", type=float, default=None, help="Horizontal FoV; default 2 atan(1.25 / (r - 0.5))."
    )
    parser.add_argument(
        "--img_resolution",
        type=int,
        default=518,
        help="The session's LiTo crop (alignment target, camera pixels). Each LiTo checkpoint samples at "
        "its own training resolution.",
    )
    parser.add_argument("--session_root", type=str, default=DEFAULT_SESSION_ROOT)
    parser.add_argument("--sam3d_root", type=str, default=DEFAULT_SAM3D_ROOT)
    parser.add_argument("--mdt_teacher_dir", type=str, default=slots.DEFAULT_MDT_TEACHER_DIR)
    parser.add_argument("--no_warmup", action="store_true", help="Skip the startup run of every slot.")
    parser.add_argument(
        "--no_compile",
        action="store_true",
        help="Do not compile LiTo at all -- neither the demo's torch.compile(model) nor the trainer's own "
        "@torch.compile samplers: faster startup / warmup, slower sampling. Baselines are never compiled.",
    )
    return parser


def setup(parser: argparse.ArgumentParser, args: argparse.Namespace) -> None:
    """Load every slot and the session store from parsed CLI args (no server started).

    Args:
        parser:
            argparse.ArgumentParser, For consistent per-slot flag errors.
        args:
            argparse.Namespace, `build_parser` output.
    """
    global STORE, CAMERA
    entries = args.checkpoint_url
    n = len(entries)
    names = _per_slot(parser, args.name, n, "--name")
    multi_samplers = _per_slot(parser, args.multi_sampler, n, "--multi_sampler")
    align_modes = _per_slot(parser, args.align, n, "--align")
    families = [slots.parse_slot_entry(e)[0] for e in entries]
    if args.device:
        if len(args.device) != n:
            parser.error(f"--device given {len(args.device)} value(s) but --checkpoint_url has {n}")
        devices = [torch.device(d) for d in args.device]
    else:
        count = torch.cuda.device_count()
        devices = [torch.device(f"cuda:{i if i < count else 0}") for i in range(n)]
        if n > count:
            print(f"[Warning] {n} slots but {count} GPU(s): slots beyond {count} share cuda:0")

    # Before anything imports lito (TRELLIS backend env vars latch at import).
    slots.prepare_imports(families, sam3d_root=args.sam3d_root)
    import fastapi_flito_demo  # noqa: F401  (rembg session + LiTo preprocessing / loading)

    CAMERA = alignment.canonical_cond_camera(args.cond_radius, args.cond_fov_deg, args.img_resolution)
    SETTINGS.update(normalize=args.normalize, img_resolution=int(args.img_resolution))
    print(f"[Camera] radius={CAMERA.radius}, fov_h={CAMERA.fov_h_deg:.1f} deg at {CAMERA.px}px")

    for i, (entry, device) in enumerate(zip(entries, devices)):
        slot_id = chr(ord("a") + i)
        print(f"\nLoading slot {slot_id} ({families[i]}) on {device}...")
        SLOTS[slot_id] = slots.load_slot(
            slot_id=slot_id,
            entry=entry,
            device=device,
            name=names[i],
            multi_sampler=multi_samplers[i],
            align_mode=align_modes[i],
            download_dir_root=os.path.join(REPO_ROOT, "artifacts", "checkpoints"),
            mdt_teacher_dir=args.mdt_teacher_dir,
            compile_model=not args.no_compile,
        )
    STORE = session.SessionStore(root=args.session_root, slot_table=SLOTS)
    # Before anything runs slots concurrently (warmup, or the first /generate-stream).
    slots.prime_cuda_linalg([s.device for s in SLOTS.values()])

    if not args.no_warmup:
        print("\n[Warmup] Running every slot once to compile...")
        warmup(args.img_resolution)


def main():
    # `kill -USR1 <pid>` prints every thread's stack to stderr without stopping the server: the way to
    # see what a slot that looks hung (e.g. in warmup) is actually waiting on.
    import faulthandler
    import signal

    faulthandler.register(signal.SIGUSR1, all_threads=True, chain=False)
    print(f"[Debug] pid {os.getpid()}: `kill -USR1 {os.getpid()}` dumps all thread stacks", flush=True)
    parser = build_parser()
    args = parser.parse_args()
    setup(parser, args)
    print(f"\nStarting server on http://0.0.0.0:{args.port}")
    uvicorn.run(app, host="0.0.0.0", port=args.port, log_level="info")


if __name__ == "__main__":
    main()
