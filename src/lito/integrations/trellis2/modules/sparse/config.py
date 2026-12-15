#
# For licensing of Apple's modifications see the LICENSE file at the root of this repository.
# Modifications Copyright (C) 2026 Apple Inc. All Rights Reserved.
#
# Modified from TRELLIS.2 https://github.com/microsoft/TRELLIS.2/blob/75fbf01/trellis2/modules/sparse/config.py
# Copyright (c) Microsoft Corporation. MIT License: see LICENSE in lito/integrations/trellis2.
# Changes: FlexGEMM is the only convolution backend ('none' where it is not installed); no attention backend; the
# environment no longer selects the backend and nothing is printed at import.
#
from typing import *

CONV = "flex_gemm"
DEBUG = False


def set_conv_backend(backend: Literal["none", "flex_gemm"]):
    global CONV
    assert backend in ("none", "flex_gemm"), backend
    CONV = backend


def set_debug(debug: bool):
    global DEBUG
    DEBUG = debug
