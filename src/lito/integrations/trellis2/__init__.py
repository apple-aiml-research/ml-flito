#
# For licensing see accompanying LICENSE file.
# Copyright (C) 2026 Apple Inc. All Rights Reserved.
#
"""
A vendored subset of TRELLIS.2 (https://github.com/microsoft/TRELLIS.2, MIT; see LICENSE and NOTICE here): what the
shape and material decoders of TRELLIS.2-4B need for inference, the demo's "PBR mesh" (`lito.models.ovoxel_mesh`).
Their sparse convolutions run on FlexGEMM, on CUDA or as Metal FlexGEMM under torch MPS. `trellis2_utils.load_decoder`
builds a decoder from a released checkpoint.
"""
