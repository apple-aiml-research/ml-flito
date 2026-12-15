#!/usr/bin/env python
#
# For licensing see accompanying LICENSE file.
# Copyright (C) 2026 Apple Inc. All Rights Reserved.
#
"""
Re-render a comparison-demo session's snapshots (transparent RGBA PNGs) or 360 videos (MP4), without
loading any model.

Every "Render current view" click is logged in ``<session>/session.json`` (``renders``) with its
camera and each slot's state at that moment (alignment mode, normalization, manual rotation / scale /
translation). This replays those records, e.g. at a higher resolution, through the same code path as
the demo (`compare_demo.figure.render_snapshot`). "Render 360 video" clicks are logged the same way
(``videos``) and replayed with ``--kind videos`` (`compare_demo.figure.render_orbit_video`).

Usage (at repo root):
    pixi run python demos/compare/render_compare_session.py \
        --session results/compare_sessions/<session_id> --width 2048 --height 2048

    # some snapshots only, at their original size
    pixi run python demos/compare/render_compare_session.py --session <dir> --renders r01 r03

    # 360 videos, e.g. v01 at 1024x1024 (same frames / fps / background as recorded)
    pixi run python demos/compare/render_compare_session.py --session <dir> --kind videos --renders v01 \
        --width 1024 --height 1024
"""

import argparse
import os

from compare_demo import figure

import torch


def main():
    parser = argparse.ArgumentParser(description="Re-render a comparison-demo session's snapshots offline")
    parser.add_argument("--session", type=str, required=True, help="Session directory (has session.json).")
    parser.add_argument("--width", type=int, default=None, help="Default: each snapshot's own width.")
    parser.add_argument("--height", type=int, default=None, help="Default: each snapshot's own height.")
    parser.add_argument("--kind", type=str, default="figures", choices=["figures", "videos"])
    parser.add_argument(
        "--renders", type=str, nargs="+", default=None, help="Render / video ids, e.g. r01 or v01 (default: all)."
    )
    parser.add_argument("--device", type=str, default="cuda:0")
    parser.add_argument(
        "--out_subdir",
        type=str,
        default=None,
        help="Output folder under the session (default: renders_rerender / videos_rerender).",
    )
    args = parser.parse_args()

    videos = args.kind == "videos"
    out_subdir = args.out_subdir or ("videos_rerender" if videos else "renders_rerender")
    common = dict(
        session_dir=args.session,
        width=args.width,
        height=args.height,
        out_subdir=out_subdir,
        default_device=torch.device(args.device),
    )
    if videos:
        outputs = figure.rerender_videos(video_ids=args.renders, **common)
    else:
        outputs = figure.rerender_session(render_ids=args.renders, **common)
    for o in outputs:
        print(f"{o['video_id' if videos else 'render_id']:>6}  {o['slot_id']}  {os.path.join(args.session, o['path'])}")
    print(f"{len(outputs)} {'video' if videos else 'render'}(s) in {os.path.join(args.session, out_subdir)}")


if __name__ == "__main__":
    main()
