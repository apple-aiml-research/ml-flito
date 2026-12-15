#
# For licensing see accompanying LICENSE file.
# Copyright (C) 2026 Apple Inc. All Rights Reserved.
#
"""The O-Voxel decoder ("head"): LiTo tokens -> TRELLIS.2's shape / material latents at the occupied cells of the 64^3
O-Voxel latent grid. The demo's "PBR mesh" decodes those latents with TRELLIS.2's decoders (`lito.models.ovoxel_mesh`)."""

import typing as T

import torch

from lito.models.layers import get_pos_enc_cls
from lito.models.point_decoder import get_output_mlp
from lito.models.spoint_encoder import SPointPerceiverEncoder
from plibs.ppoint import PackedPoint


class OVoxelDecoder(torch.nn.Module):
    """
    Predicts normalized TRELLIS.2 latents at given O-Voxel latent cells (one query per cell), mirroring
    `GaussianDecoderXv`.

    query (cell centre xyz_w + Fourier) -> linear + mlp ──────┐
    kv (LiTo tokens + their xyz_w + Fourier) -> mlp ──────────┴> perceiver -> h
    shape = shape_mlp(h)                         (bm, dim_shape)
    material = material_mlp([h, sg(shape)])      (bm, dim_material)

    The shape prediction is an internal input of the material head, as h is: both heads read the same perceiver
    output, so training and inference see the same inputs and no teacher forcing is needed. The final layers start at
    zero, so the first prediction is the mean latent (0 in normalized units).
    """

    def __init__(
        self,
        dim_latent: int,
        given_point_inputs: T.List[str],  # 'xyz', 'xyz_encoded'
        num_given_mlp_layers: int,
        # perceiver
        perceiver_dim: int,
        perceiver_num_blocks: int,
        perceiver_num_self_attn: int,
        perceiver_cross_attn_type: str,  # 'global', 'localized_knn', 'localized_voxel'
        perceiver_self_attn_type: str,  # 'global', 'localized_knn', 'localized_voxel'
        extra_latent_inputs: T.List[str] = None,  # "latent_xyz", "latent_xyz_encoded"
        num_latent_mlp_layers: int = 0,
        # perceiver attention settings
        perceiver_num_in_cluster: T.Union[int, T.List[int]] = None,
        perceiver_num_clusters: T.Union[int, T.List[int]] = None,
        perceiver_cross_cell_widths: T.Union[float, T.List[float]] = None,
        perceiver_self_cell_widths: T.Union[float, T.List[float]] = None,
        # outputs
        dim_shape: int = 32,
        dim_material: int = 32,
        num_output_mlp_layers: int = 2,
        use_material: bool = True,
        detach_shape_for_material: bool = True,
        zero_init_output: bool = True,
        # attention, mlp
        num_heads: int = 8,
        mlp_type: str = "swiglu",
        linear_in_attn_add_bias: bool = True,
        mlp_add_bias: bool = False,
        # positional encoding for point
        pos_enc_name_xyz: str = "fourier",
        pos_enc_config: T.Dict[str, T.Any] = dict(
            dim_pos=3,
            include_input=False,
            min_freq_log2=0,
            max_freq_log2=12,
            num_freqs=32,
            log_sampling=True,
        ),
        use_fp32_for_final_layer: bool = True,
    ):
        """
        Args:
            dim_latent:
                dimension of a LiTo token.
            given_point_inputs:
                query features: 'xyz' (the cell centre xyz_w) and / or 'xyz_encoded' (its positional encoding).
            num_given_mlp_layers:
                mlp layers after the query linear (0: none).
            perceiver_*:
                as `GaussianDecoderXv`; queries attend to the LiTo tokens, then (locally) to each other.
            extra_latent_inputs:
                appended to each LiTo token: 'latent_xyz' and / or 'latent_xyz_encoded' (needs keep_latent_coord).
            num_latent_mlp_layers:
                mlp layers on the (extended) LiTo tokens (0: none).
            dim_shape, dim_material:
                latent channels of TRELLIS.2's shape / material VAEs (32 for TRELLIS.2-4B).
            num_output_mlp_layers:
                mlp layers of each head before its final linear layer.
            use_material:
                build the material head.
            detach_shape_for_material:
                the material head reads the shape prediction without back-propagating into it, so the shape head
                stays a pure shape regressor (the material loss still trains the shared perceiver through h).
            zero_init_output:
                zero the heads' final linear layers.
            use_fp32_for_final_layer:
                run the heads' final linear layers in fp32 (the latents are regression targets).
        """
        super().__init__()
        self.dim_latent = dim_latent
        self.given_point_inputs = given_point_inputs
        self.dim_shape = dim_shape
        self.dim_material = dim_material
        self.use_material = use_material
        self.detach_shape_for_material = detach_shape_for_material

        # query
        self.xyz_encoding = get_pos_enc_cls(pos_enc_name_xyz)(
            **pos_enc_config,
        )
        assert self.given_point_inputs is not None
        dim_query_in = 0
        for name in self.given_point_inputs:
            if name == "xyz":
                dim_query_in += 3
            elif name == "xyz_encoded":
                dim_query_in += self.xyz_encoding.dim_out
            else:
                raise NotImplementedError(name)
        self.point_linear = torch.nn.Linear(
            in_features=dim_query_in,
            out_features=perceiver_dim,
        )
        if num_given_mlp_layers is not None and num_given_mlp_layers > 0:
            self.point_mlp = get_output_mlp(
                dim_in=perceiver_dim,
                dim_hidden=perceiver_dim,
                dim_out=perceiver_dim,
                num_layers=num_given_mlp_layers,
                mlp_type=mlp_type,
                mlp_add_bias=mlp_add_bias,
                contract=False,
            )
        else:
            self.point_mlp = None

        # kv: LiTo tokens, optionally with their coordinates
        self.extra_latent_inputs = extra_latent_inputs if extra_latent_inputs is not None else []
        dim_kv_in = self.dim_latent
        for name in self.extra_latent_inputs:
            if name == "latent_xyz":
                dim_kv_in += 3
            elif name == "latent_xyz_encoded":
                dim_kv_in += self.xyz_encoding.dim_out
            else:
                raise NotImplementedError(name)
        if num_latent_mlp_layers is not None and num_latent_mlp_layers > 0:
            self.latent_mlp = get_output_mlp(
                dim_in=dim_kv_in,
                dim_hidden=perceiver_dim,
                dim_out=perceiver_dim,
                num_layers=num_latent_mlp_layers,
                mlp_type="swiglu_raw" if mlp_type == "swiglu" else mlp_type,  # as GaussianDecoderXv
                mlp_add_bias=mlp_add_bias,
                contract=False,
            )
            dim_kv = perceiver_dim
        else:
            self.latent_mlp = None
            dim_kv = dim_kv_in

        self.perceiver = SPointPerceiverEncoder(
            dim_latent=perceiver_dim,  # query
            dim_token=dim_kv,  # kv
            num_blocks=perceiver_num_blocks,
            dim_qkv=perceiver_dim,
            cross_attn_type=perceiver_cross_attn_type,
            self_attn_type=perceiver_self_attn_type,
            num_in_cluster=perceiver_num_in_cluster,
            num_clusters=perceiver_num_clusters,
            cross_cell_widths=perceiver_cross_cell_widths,
            self_cell_widths=perceiver_self_cell_widths,
            num_self_attn=perceiver_num_self_attn,
            num_self_heads=num_heads,
            num_cross_heads=num_heads,
            dropout_prob=0,
            use_rmsnorm=True,
            mlp_ratio=4,
            mlp_type=mlp_type,
            linear_in_attn_add_bias=linear_in_attn_add_bias,
            mlp_add_bias=mlp_add_bias,
            add_kv_linear=True,
        )

        # heads
        self.shape_mlp = get_output_mlp(
            dim_in=perceiver_dim,
            dim_hidden=perceiver_dim,
            dim_out=dim_shape,
            num_layers=num_output_mlp_layers,
            mlp_type=mlp_type,
            mlp_add_bias=mlp_add_bias,
            contract=False,
            force_fp32_for_final_layer=use_fp32_for_final_layer,
        )
        if self.use_material:
            self.material_mlp = get_output_mlp(
                dim_in=perceiver_dim + dim_shape,
                dim_hidden=perceiver_dim,
                dim_out=dim_material,
                num_layers=num_output_mlp_layers,
                mlp_type=mlp_type,
                mlp_add_bias=mlp_add_bias,
                contract=False,
                force_fp32_for_final_layer=use_fp32_for_final_layer,
            )
        else:
            self.material_mlp = None

        if zero_init_output:
            for mlp in [self.shape_mlp, self.material_mlp]:
                if mlp is not None:
                    torch.nn.init.zeros_(mlp[-1].linear.weight)  # FinalLayer
                    torch.nn.init.zeros_(mlp[-1].linear.bias)

    def forward(
        self,
        latent_coord: PackedPoint,
        latent: torch.Tensor,
        ovoxel_xyz_w: PackedPoint,
        use_grad_checkpointing: bool = False,
        attn_backend: str = "xformers",
    ) -> T.Dict[str, T.Optional[torch.Tensor]]:
        """
        Predict normalized TRELLIS.2 latents at O-Voxel latent cells.

        Args:
            latent_coord:
                (bl, 3) packed xyz_w of the LiTo tokens (LiTo world frame, [-1, 1]^3); seq_lens mark the samples.
            latent:
                (bl, d) LiTo tokens.
            ovoxel_xyz_w:
                (bm, 3) packed xyz_w of the centres of the occupied 64^3 O-Voxel latent cells to predict, one query per
                cell (`ovoxel_mesh.cell_centres_xyz_w`); seq_lens: cells per sample, same batch order as latent_coord.
            use_grad_checkpointing:
                checkpoint the perceiver blocks.
            attn_backend:
                "xformers", "flash" or "pytorch" (CPU / MPS).

        Returns:
            shape:
                (bm, dim_shape) normalized shape latent, fp32 if use_fp32_for_final_layer.
            material:
                (bm, dim_material) normalized material latent, or None without the material head.
            feature:
                (bm, perceiver_dim) perceiver output.
        """
        assert isinstance(latent_coord, PackedPoint), f"{type(latent_coord)}"
        assert isinstance(ovoxel_xyz_w, PackedPoint), f"{type(ovoxel_xyz_w)}"
        assert latent_coord.batch_size == ovoxel_xyz_w.batch_size, (
            f"{latent_coord.batch_size=} != {ovoxel_xyz_w.batch_size=}"
        )

        # query: one per O-Voxel latent cell
        init_query = []
        for name in self.given_point_inputs:
            if name == "xyz":
                init_query.append(ovoxel_xyz_w.coord)  # (bm, 3)
            elif name == "xyz_encoded":
                init_query.append(self.xyz_encoding(ovoxel_xyz_w.coord))  # (bm, d)
            else:
                raise NotImplementedError(name)
        init_query = torch.cat(init_query, dim=-1) if len(init_query) > 1 else init_query[0]  # (bm, d)
        init_query = self.point_linear(init_query)  # (bm, d)
        if self.point_mlp is not None:
            init_query = self.point_mlp(init_query)  # (bm, d)

        # kv
        kv = [latent]  # (bl, dim_latent)
        for name in self.extra_latent_inputs:
            if name == "latent_xyz":
                kv.append(latent_coord.coord)  # (bl, 3)
            elif name == "latent_xyz_encoded":
                kv.append(self.xyz_encoding(latent_coord.coord))  # (bl, d)
            else:
                raise NotImplementedError(name)
        kv = torch.cat(kv, dim=-1) if len(kv) > 1 else kv[0]  # (bl, d)
        if self.latent_mlp is not None:
            kv = self.latent_mlp(kv)  # (bl, d)

        # perceiver
        feature = self.perceiver(
            input_tokens=kv,  # kv  (bl, d)
            latent_tokens=init_query,  # query  (bm, d)
            coord_input_tokens=latent_coord,  # (bl, 3)
            coord_latents=ovoxel_xyz_w,  # (bm, 3)
            use_grad_checkpointing=use_grad_checkpointing,
            attn_backend=attn_backend,
        )  # (bm, d)

        # heads
        shape = self.shape_mlp(feature)  # (bm, dim_shape)
        if self.material_mlp is not None:
            shape_in = shape.detach() if self.detach_shape_for_material else shape  # (bm, dim_shape)
            material = self.material_mlp(
                torch.cat([feature, shape_in.to(dtype=feature.dtype)], dim=-1)  # (bm, d + dim_shape)
            )  # (bm, dim_material)
        else:
            material = None

        return dict(
            shape=shape,  # (bm, dim_shape)
            material=material,  # (bm, dim_material) or None
            feature=feature,  # (bm, d)
        )
