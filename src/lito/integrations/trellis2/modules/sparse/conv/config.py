#
# For licensing of Apple's modifications see the LICENSE file at the root of this repository.
# Modifications Copyright (C) 2026 Apple Inc. All Rights Reserved.
#
# Modified from TRELLIS.2 https://github.com/microsoft/TRELLIS.2/blob/75fbf01/trellis2/modules/sparse/conv/config.py
# Copyright (c) Microsoft Corporation. MIT License: see LICENSE in lito/integrations/trellis2.
# Changes: no spconv setting.
#
FLEX_GEMM_ALGO = "masked_implicit_gemm_splitk"  # 'explicit_gemm', 'implicit_gemm', 'implicit_gemm_splitk', 'masked_implicit_gemm', 'masked_implicit_gemm_splitk'
FLEX_GEMM_HASHMAP_RATIO = 2.0  # Ratio of hashmap size to input size
