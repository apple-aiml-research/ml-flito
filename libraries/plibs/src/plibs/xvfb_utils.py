#
# For licensing see accompanying LICENSE file.
# Copyright (C) 2026 Apple Inc. All Rights Reserved.
#
"""Start a virtual X server (Xvfb) for headless OpenGL rendering on Linux.

Some libraries render through an X11 / GLX OpenGL context and abort when there is no display. The
prime example is Open3D's Filament backend (``OffscreenRenderer``, ``o3d.visualization.draw``, ...)
as built here: with no display it calls ``XOpenDisplay()``, fails, and hard-``exit()``s ("Failed to
open X display.") -- killing the whole process. ``start_xvfb_headless()`` starts a virtual X server
(Xvfb) with software GL and points ``$DISPLAY`` at it, so the GLX backend finds a display. It also
helps other GLX apps (e.g. Blender, the legacy Open3D visualizer).

This module imports no open3d, so it is safe to call ``start_xvfb_headless()`` *before*
``import open3d`` (its env vars are actually read when the GL context is created -- i.e. at renderer
construction -- but calling it first is the simplest guarantee).

Example:
    from plibs.xvfb_utils import start_xvfb_headless

    # No-op on macOS / when a real display exists; starts Xvfb on headless Linux.
    start_xvfb_headless()

    import open3d as o3d
    from open3d.visualization import rendering

    renderer = rendering.OffscreenRenderer(640, 480)  # now works headless
    # ... add geometry, set the camera ...
    image = renderer.render_to_image()  # (h, w, 3) uint8

Requires the ``Xvfb`` binary (``env/setup.sh`` installs it: ``apt-get install xvfb``) and the
``xvfbwrapper`` package (declared in ``pyproject.toml``).
"""

import os
import sys

# Persists across a module reload (e.g. ``%autoreload``) within a process, unlike the module-level
# ``_xvfb`` handle -- so a reload can't lose track of a running server and spawn a duplicate.
_XVFB_ENV_FLAG = "PLIBS_XVFB_STARTED"
_xvfb = None  # in-process handle, kept only so the atexit hook can stop the server


def start_xvfb_headless(
    width: int = 1280,
    height: int = 1024,
    colordepth: int = 24,
    software_gl: bool = True,
    force: bool = False,
) -> bool:
    """
    Start a virtual X server (Xvfb) so X11 / GLX OpenGL rendering works headless on Linux.

    The motivating use is Open3D's Filament renderer, which otherwise hard-exits without a display
    (see the module docstring). Idempotent and safe to call unconditionally at the top of a script /
    notebook: call it before constructing a renderer (the env vars it sets are read at GL-context
    creation, not at ``import open3d``); this module imports no open3d, so calling it before
    ``import open3d`` is also fine.

    On headless Linux it starts Xvfb, points ``$DISPLAY`` at it, forces software GL
    (``LIBGL_ALWAYS_SOFTWARE`` -- Xvfb exposes no GPU GLX), and marks the process as launched (read
    by :func:`is_xvfb_launched`). Registers an ``atexit`` hook to stop the server.

    Args:
        width:
            Virtual screen width in pixels. Bounds the offscreen framebuffer, not the render size.
        height:
            Virtual screen height in pixels.
        colordepth:
            Virtual screen color depth in bits.
        software_gl:
            If True, set ``LIBGL_ALWAYS_SOFTWARE=1`` so Mesa uses the llvmpipe software rasterizer
            (Xvfb provides no hardware GLX). Leave True unless the box has a real GLX-capable server.
        force:
            If True, start Xvfb even when a real display (``$DISPLAY`` / ``$WAYLAND_DISPLAY``) exists.

    Returns:
        True if running on a virtual Xvfb display (started by this call or a prior one); False if
        skipped (non-Linux, or a real display is used and ``force`` is False).

    Raises:
        RuntimeError: On Linux if the ``xvfbwrapper`` package or the ``Xvfb`` binary is missing.
    """
    global _xvfb

    if sys.platform != "linux":
        return False  # macOS / Windows: a native windowed GL context is available, no Xvfb needed
    if _xvfb is not None or os.environ.get(_XVFB_ENV_FLAG) == "1":
        return True  # already started (this call, a prior one, or a pre-reload incarnation)
    if not force and (os.environ.get("DISPLAY") or os.environ.get("WAYLAND_DISPLAY")):
        return False  # a real display (or an outer xvfb-run) already exists -- use it

    import atexit  # lazy: nothing extra imported on macOS / when this is a no-op

    try:
        from xvfbwrapper import Xvfb
    except ImportError as e:
        raise RuntimeError(
            "start_xvfb_headless() needs the 'xvfbwrapper' package (declared in pyproject.toml); "
            "install it into this environment."
        ) from e

    xvfb = Xvfb(width=width, height=height, colordepth=colordepth)
    try:
        xvfb.start()  # picks a free display number and sets os.environ["DISPLAY"]
    except OSError as e:  # xvfbwrapper raises when the Xvfb binary is not on PATH
        raise RuntimeError(
            "start_xvfb_headless() could not start Xvfb -- is the 'Xvfb' binary installed? "
            "On Ubuntu: `apt-get install xvfb` (env/setup.sh installs it)."
        ) from e

    _xvfb = xvfb
    if software_gl:
        os.environ.setdefault("LIBGL_ALWAYS_SOFTWARE", "1")  # llvmpipe: Xvfb exposes no GPU GLX
    os.environ[_XVFB_ENV_FLAG] = "1"  # mark launched (read by is_xvfb_launched; survives reload)
    atexit.register(xvfb.stop)  # tear the virtual server down with the process
    print(f"start_xvfb_headless: started Xvfb on DISPLAY={os.environ.get('DISPLAY')} (software GL)", flush=True)
    return True


def is_xvfb_launched() -> bool:
    """
    Whether this process launched a virtual Xvfb display via :func:`start_xvfb_headless`.

    Useful for guarding interactive viewers (``o3d.visualization.draw`` / ``.show()``): a virtual
    Xvfb display cannot show a window a user can see or close, so skip those when this is True. The
    check reads a process env flag, so it stays correct across a module reload (``%autoreload``).

    Returns:
        True if Xvfb was started in this process; False otherwise (macOS / Windows, or a real
        display is in use).
    """
    return _xvfb is not None or os.environ.get(_XVFB_ENV_FLAG) == "1"
