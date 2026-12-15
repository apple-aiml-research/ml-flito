#
# For licensing of Apple's modifications see the LICENSE file at the root of this repository.
# Modifications Copyright (C) 2026 Apple Inc. All Rights Reserved.
#
# Modified from TRELLIS.2 https://github.com/microsoft/TRELLIS.2/blob/75fbf01/trellis2/modules/sparse/__init__.py
# Copyright (c) Microsoft Corporation. MIT License: see LICENSE in lito/integrations/trellis2.
# Changes: only the names the SC-VAE decoders use (no attention, norms, activations, serialization or transformers).
#
import importlib

from . import config

__attributes = {
    "VarLenTensor": "basic",
    "varlen_cat": "basic",
    "varlen_unbind": "basic",
    "SparseTensor": "basic",
    "sparse_cat": "basic",
    "sparse_unbind": "basic",
    "SparseLinear": "linear",
    "SparseConv3d": "conv",
    "SparseChannel2Spatial": "spatial",
}

__submodules = ["conv"]

__all__ = list(__attributes.keys()) + __submodules


def __getattr__(name):
    if name not in globals():
        if name in __attributes:
            module_name = __attributes[name]
            module = importlib.import_module(f".{module_name}", __name__)
            globals()[name] = getattr(module, name)
        elif name in __submodules:
            module = importlib.import_module(f".{name}", __name__)
            globals()[name] = module
        else:
            raise AttributeError(f"module {__name__} has no attribute {name}")
    return globals()[name]
