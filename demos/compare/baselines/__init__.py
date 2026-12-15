#
# For licensing see accompanying LICENSE file.
# Copyright (C) 2026 Apple Inc. All Rights Reserved.
#
"""Glue that runs the comparison demo's baselines and places their outputs in LiTo's frame.

    sam3d   SAM 3D Objects, released and with its distilled samplers (``third_party/sam-3d-objects``)
    mdt     TRELLIS (``third_party/TRELLIS``) and MDT-dist, which is TRELLIS with MDT-dist's two flow
            transformers

Kept next to the demo rather than in ``src/lito``: it imports the baselines' own packages, which the
rest of the repository does not need.
"""
