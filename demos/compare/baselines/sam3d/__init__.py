#
# For licensing see accompanying LICENSE file.
# Copyright (C) 2026 Apple Inc. All Rights Reserved.
#
"""SAM 3D Objects baseline: load the released pipeline (`runtime`), sample it (`runner`), and place its
gaussians in LiTo's frame (`align`).

Import `runtime` before any ``sam3d_objects`` submodule: it picks the attention backends that those
modules read at import time.
"""

import os

# sam3d_objects/__init__.py imports a `sam3d_objects.init` module that is not part of the open-source
# release; the upstream notebook/inference.py skips it the same way.
os.environ.setdefault("LIDRA_SKIP_INIT", "true")
