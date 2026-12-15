#
# For licensing see accompanying LICENSE file.
# Copyright (C) 2026 Apple Inc. All Rights Reserved.
#
# Diffusion Transformer with self-attention conditioning.
# Instead of cross-attention, conditioning tokens are concatenated with latent tokens
# and processed jointly through self-attention in every block.

# This is designed to be used with improved mean flow.

import math
import typing as T

import einops
from timm.models.vision_transformer import Mlp

import torch
from torch import nn

from lito.models.dit import ConditionEmbedder, SwiGLUFeedForward, pixart_modulate
from lito.models.layers import FinalLayer, FinalLayerWithRMSNorm, RMSNorm, SelfAttentionLayer, SinusoidalEmbedder
from lito.script_utils import config_utils


class FullSelfDiTBlock(nn.Module):
    """
    DiT block with self-attention only (no cross-attention).
    Conditioning tokens are expected to be concatenated into the input sequence.

    The ode time embedding is through adaptive layernorm.
    """

    def __init__(
        self,
        dim_hidden: int,
        num_heads: int,
        mlp_ratio: float = 4.0,
        use_rmsnorm: bool = True,
        use_swiglu: bool = False,
        use_adaln: bool = True,
        norm_type: str = "layernorm",
        # rope (off by default)
        use_rope: bool = False,
        rope_dim_coord: T.Optional[int] = None,
        rope_freq_bases: T.Optional[T.Union[float, T.List[float]]] = None,
        rope_num_feature_dims: T.Optional[T.Union[int, T.List[int]]] = None,
    ):
        super().__init__()

        if use_adaln:
            assert norm_type == "layernorm", f"{norm_type}"

        self.dim_hidden = dim_hidden
        self.attn = SelfAttentionLayer(
            dim_in=dim_hidden,
            dim_qkv=dim_hidden,
            num_heads=num_heads,
            use_rmsnorm=use_rmsnorm,
            use_rope=use_rope,
            rope_dim_coord=rope_dim_coord,
            rope_freq_bases=rope_freq_bases,
            rope_num_feature_dims=rope_num_feature_dims,
        )
        if norm_type == "layernorm":
            self.norm1 = nn.LayerNorm(dim_hidden, elementwise_affine=False, eps=1e-6)
            self.norm2 = nn.LayerNorm(dim_hidden, elementwise_affine=False, eps=1e-6)
        elif norm_type == "rmsnorm":
            self.norm1 = RMSNorm(dim_hidden, eps=1e-6)
            self.norm2 = RMSNorm(dim_hidden, eps=1e-6)
        else:
            raise NotImplementedError(norm_type)

        # zero initialize the influence of attention and mlp
        self.attn_scale = torch.nn.parameter.Parameter(torch.zeros(self.dim_hidden))  # (d,)
        self.mlp_scale = torch.nn.parameter.Parameter(torch.zeros(self.dim_hidden))  # (d,)

        # to be compatible with lower version pytorch
        approx_gelu = lambda: nn.GELU(approximate="tanh")
        if use_swiglu:
            self.mlp = SwiGLUFeedForward(
                dim_hidden,
                int(dim_hidden * mlp_ratio),
            )
        else:
            self.mlp = Mlp(
                in_features=dim_hidden,
                hidden_features=int(dim_hidden * mlp_ratio),
                act_layer=approx_gelu,
                drop=0,  # important (in case jvp and forward are run separately)
            )

        self.use_adaln = use_adaln
        if self.use_adaln:
            self.scale_shift_table = nn.Parameter(torch.randn(6, dim_hidden) / dim_hidden**0.5)
        else:
            self.scale_shift_table = None

    def norm2_ffn(
        self,
        x: torch.Tensor,  # (b, seq_len, c)
        y: torch.Tensor,  # (b, seq_len, c)
        gate_mlp: torch.Tensor = None,  # (b, 1, c)
        shift_mlp: torch.Tensor = None,  # (b, 1, c)
        scale_mlp: torch.Tensor = None,  # (b, 1, c)
    ) -> torch.Tensor:
        x = x + y

        if self.use_adaln:
            x = x + (gate_mlp * self.mlp_scale) * self.mlp(pixart_modulate(self.norm2(x), shift_mlp, scale_mlp))
        else:
            # prenorm
            x = x + self.mlp_scale * self.mlp(self.norm2(x))

        return x  # (b, seq_len, c)

    def forward(
        self,
        x: torch.Tensor,  # (b, seq_len, c)
        t: T.Optional[torch.Tensor] = None,  # (b, 6 * c)
        attn_backend: str = None,
        ffn_use_grad_checkpointing: bool = False,
        rope_coord: T.Optional[torch.Tensor] = None,  # (b, seq_len, nc)
        rope_use_grad_checkpointing: bool = False,
    ) -> torch.Tensor:
        B, N, C = x.shape

        if self.use_adaln:
            assert t is not None

            shift_msa, scale_msa, gate_msa, shift_mlp, scale_mlp, gate_mlp = (
                self.scale_shift_table[None] + t.reshape(B, 6, -1)
            ).chunk(6, dim=1)  # list of 6 (b, 1, c)

            y = (
                (gate_msa * self.attn_scale)  # (b, 1, c)
                * self.attn(
                    x=pixart_modulate(self.norm1(x), shift_msa, scale_msa),
                    attn_backend=attn_backend,
                    rope_coord=rope_coord,
                    rope_use_grad_checkpointing=rope_use_grad_checkpointing,
                ).reshape(B, N, C)
            )

            if ffn_use_grad_checkpointing:
                x = torch.utils.checkpoint.checkpoint(
                    self.norm2_ffn,
                    x,
                    y,
                    gate_mlp,
                    shift_mlp,
                    scale_mlp,
                    use_reentrant=False,
                )
            else:
                x = self.norm2_ffn(x=x, y=y, gate_mlp=gate_mlp, shift_mlp=shift_mlp, scale_mlp=scale_mlp)

        else:
            y = self.attn_scale * self.attn(
                x=self.norm1(x),
                attn_backend=attn_backend,
                rope_coord=rope_coord,
                rope_use_grad_checkpointing=rope_use_grad_checkpointing,
            )  # (b, n, c)
            if ffn_use_grad_checkpointing:
                x = torch.utils.checkpoint.checkpoint(
                    self.norm2_ffn,
                    x,
                    y,
                    use_reentrant=False,
                )
            else:
                x = self.norm2_ffn(x=x, y=y)

        return x


class MultiHeadFullSelfDiffusionTransformer(nn.Module):
    """
    Velocity decoder that takes (noisy) latents and additional
    conditioning tokens as input, and outputs the estimated velocity.

    The conditioning tokens are concatenated with the latent tokens
    and processed jointly through self-attention in every block.

    The additional conditioning (eg, time step, cfg scale) are also
    concatenated into the input sequence.

    Final sequence:
    [latent, cond_tokens, start_time x n, end_time x n, cfg_scale x n]

    Multihead:
        the last L blocks has H heads
    """

    def __init__(
        self,
        num_latent: int,
        dim_latent: int,
        dim_cond_token: int = None,  # None: no cond input is used
        #
        num_time_start_tokens: int = 0,  # number of tokens to use as input
        num_time_end_tokens: int = 0,  # number of tokens to use as input
        num_time_delta_tokens: int = 0,  # number of tokens for time_delta = time_end - time_start
        num_cfg_scale_tokens: int = 0,  # number of tokens to use as input
        num_cfg_start_time_tokens: int = 0,
        num_cfg_end_time_tokens: int = 0,
        use_adaln_time_start: bool = False,
        use_adaln_time_end: bool = False,
        use_adaln_time_delta: bool = False,
        use_adaln_cfg_scale: bool = False,
        use_adaln_cfg_start_time: bool = False,
        use_adaln_cfg_end_time: bool = False,
        #
        patch_size: int = 1,
        # block
        num_shared_blocks: int = 28,
        num_modality_blocks: int = 0,  # total blocks = num_shared_blocks + num_modality_blocks
        num_modalities: int = 1,
        # feature
        dim_hidden: int = 1152,
        num_self_heads: int = 18,
        use_rmsnorm: bool = True,
        use_swiglu: bool = True,
        mlp_ratio: float = 4,
        norm_type: str = "rmsnorm",
        # positional encoding
        learn_positional_encoding: bool = True,
        # output
        dim_output: int = None,
        # rope (off by default; preserves backward compat)
        use_rope: bool = False,
        rope_dim_coord: T.Optional[int] = None,
        rope_freq_bases: T.Optional[T.Union[float, T.List[float]]] = None,
        rope_num_feature_dims: T.Optional[T.Union[int, T.List[int]]] = None,
    ):
        """
        Args:
            num_latent:
                number of latent per shape
            dim_latent:
                dimension of each latent
            dim_cond_token:
                dimension of the conditioning tokens
            dim_output:
                output dimension of the model, if None, the same as dim_point

            num_time_start_tokens:
                int, if > 0, will input as tokens to transformer as well
            use_adaln_time_start:
                bool, if true, will input through adaln as well

            use_rope:
                if True, apply rotary positional encoding to q and k inside every block's
                self-attention. When False (default), state_dict and behavior are unchanged.
            rope_dim_coord:
                number of coordinate dims `nc` for rope (e.g. 3 for xyz). Required when use_rope=True.
            rope_freq_bases:
                scalar or length-`rope_dim_coord` list of per-coord frequency bases. Required when use_rope=True.
            rope_num_feature_dims:
                None / int / length-`rope_dim_coord` list of per-coord feature-pair counts.
                None lets `apply_rope` divide `head_dim // 2` equally across coords.

        Notes:
            range of time: [0, 1]
            range of cfg_scale: [1, inf]  but we convert to 1 - 1/cfg_scale, which ranges from [0, 1]
        """

        super().__init__()
        self.num_latent = num_latent
        assert num_latent % patch_size == 0, f"num_latent {num_latent} must be divisible by patch_size {patch_size}"
        self.dim_latent = dim_latent
        self.num_latent_patch = num_latent // patch_size
        self.dim_latent_in = dim_latent * patch_size
        self.patch_size = patch_size

        self.dim_hidden = dim_hidden
        self.dim_cond_token = dim_cond_token
        self.dim_output = dim_output if dim_output is not None else dim_latent

        self.num_time_start_tokens = num_time_start_tokens
        self.num_time_end_tokens = num_time_end_tokens
        self.num_time_delta_tokens = num_time_delta_tokens
        self.num_cfg_scale_tokens = num_cfg_scale_tokens
        self.num_cfg_start_time_tokens = num_cfg_start_time_tokens
        self.num_cfg_end_time_tokens = num_cfg_end_time_tokens

        self.use_adaln_time_start = use_adaln_time_start
        self.use_adaln_time_end = use_adaln_time_end
        self.use_adaln_time_delta = use_adaln_time_delta
        self.use_adaln_cfg_scale = use_adaln_cfg_scale
        self.use_adaln_cfg_start_time = use_adaln_cfg_start_time
        self.use_adaln_cfg_end_time = use_adaln_cfg_end_time

        self.use_time_start = self.num_time_start_tokens > 0 or self.use_adaln_time_start
        self.use_time_end = self.num_time_end_tokens > 0 or self.use_adaln_time_end
        self.use_time_delta = self.num_time_delta_tokens > 0 or self.use_adaln_time_delta
        self.use_cfg_scale = self.num_cfg_scale_tokens > 0 or self.use_adaln_cfg_scale
        self.use_cfg_start_time = self.num_cfg_start_time_tokens > 0 or self.use_adaln_cfg_start_time
        self.use_cfg_end_time = self.num_cfg_end_time_tokens > 0 or self.use_adaln_cfg_end_time

        # create sinusoidal time embedders (sinusoidal encoding -> mlp) and adaln mlp
        # Uses SinusoidalEmbedder (max freq derivative ~1) instead of FourierEmbed (max ~4096)
        # to keep JVP magnitudes bounded for stable IMF compound velocity.
        self.total_input_cond_tokens = 0
        self.use_adaln = False
        time_embedder_dict = dict()
        adaln_mlp_dict = dict()
        for name, is_needed, use_adaln, num_tokens in [
            ["time_start", self.use_time_start, self.use_adaln_time_start, self.num_time_start_tokens],
            ["time_end", self.use_time_end, self.use_adaln_time_end, self.num_time_end_tokens],
            ["time_delta", self.use_time_delta, self.use_adaln_time_delta, self.num_time_delta_tokens],
            ["cfg_scale", self.use_cfg_scale, self.use_adaln_cfg_scale, self.num_cfg_scale_tokens],
            ["cfg_start_time", self.use_cfg_start_time, self.use_adaln_cfg_start_time, self.num_cfg_start_time_tokens],
            ["cfg_end_time", self.use_cfg_end_time, self.use_adaln_cfg_end_time, self.num_cfg_end_time_tokens],
        ]:
            if is_needed:
                time_embedder_dict[name] = SinusoidalEmbedder(
                    hidden_size=self.dim_hidden,
                    frequency_embedding_size=256,
                )

                if use_adaln:
                    proj = nn.Sequential(
                        nn.SiLU(),
                        nn.Linear(self.dim_hidden, 6 * self.dim_hidden, bias=True),
                    )
                    adaln_mlp_dict[name] = proj

                self.total_input_cond_tokens += num_tokens
                self.use_adaln = self.use_adaln or use_adaln

        self.time_embedder_dict = torch.nn.ModuleDict(time_embedder_dict)
        self.adaln_mlp_dict = torch.nn.ModuleDict(adaln_mlp_dict)

        # create learnable positional embedding
        init_cond_positional_encoding = torch.randn(
            self.total_input_cond_tokens,
            self.dim_hidden,
        ) / math.sqrt(self.dim_hidden)  # (num_tokens, d)
        self.cond_pos_mtx = torch.nn.Parameter(
            init_cond_positional_encoding,
            requires_grad=True,
        )  # (num_tokens, d)

        self.learn_positional_encoding = learn_positional_encoding
        init_positional_encoding = torch.zeros(self.num_latent_patch, self.dim_hidden)  # (nl, d)
        if self.learn_positional_encoding:
            self.pos_mtx = torch.nn.Parameter(init_positional_encoding, requires_grad=True)
        else:
            self.register_buffer("pos_mtx", init_positional_encoding)

        # token projection
        self.z_proj = nn.Linear(self.dim_latent_in, dim_hidden)

        # cond
        if self.dim_cond_token is not None:
            self.cond_embedder = ConditionEmbedder(
                dim_cond_token=self.dim_cond_token,
                dim_hidden=self.dim_hidden,
                cond_drop_prob=0,  # when learning cfg as conditioning, we want full control of when a cond is dropped
            )

        # rope config (plain attributes — saved via constructor config, not state_dict)
        self.use_rope = use_rope
        self.rope_dim_coord = rope_dim_coord
        self.rope_freq_bases = rope_freq_bases
        self.rope_num_feature_dims = rope_num_feature_dims
        if self.use_rope:
            assert rope_dim_coord is not None, "rope_dim_coord required when use_rope=True"
            assert rope_freq_bases is not None, "rope_freq_bases required when use_rope=True"

        # shared DiT blocks
        blocks = []
        for _ in range(num_shared_blocks):
            block = FullSelfDiTBlock(
                dim_hidden=self.dim_hidden,
                num_heads=num_self_heads,
                mlp_ratio=mlp_ratio,
                use_rmsnorm=use_rmsnorm,
                use_swiglu=use_swiglu,
                use_adaln=self.use_adaln,
                norm_type=norm_type,
                use_rope=use_rope,
                rope_dim_coord=rope_dim_coord,
                rope_freq_bases=rope_freq_bases,
                rope_num_feature_dims=rope_num_feature_dims,
            )
            blocks.append(block)
        self.shared_blocks = torch.nn.ModuleList(blocks)

        # modality blocks
        self.num_modalities = num_modalities
        self.modality_blocks = torch.nn.ModuleList()  # list of list, (num_modalities, num_modality_blocks)
        self.modality_final_layers = torch.nn.ModuleList()  # (num_modalities,)
        for midx in range(self.num_modalities):
            blocks = []
            for _ in range(num_modality_blocks):
                block = FullSelfDiTBlock(
                    dim_hidden=self.dim_hidden,
                    num_heads=num_self_heads,
                    mlp_ratio=mlp_ratio,
                    use_rmsnorm=use_rmsnorm,
                    use_swiglu=use_swiglu,
                    use_adaln=self.use_adaln,
                    norm_type=norm_type,
                    use_rope=use_rope,
                    rope_dim_coord=rope_dim_coord,
                    rope_freq_bases=rope_freq_bases,
                    rope_num_feature_dims=rope_num_feature_dims,
                )
                blocks.append(block)
            blocks = torch.nn.ModuleList(blocks)
            self.modality_blocks.append(blocks)

            # final layer (with rmsnorm)
            final_layer = FinalLayerWithRMSNorm(
                dim_input=self.dim_hidden,
                dim_output=self.dim_output * patch_size,
            )
            self.modality_final_layers.append(final_layer)

        self.initialize_weights()

    def patchify(self, x):
        b, n, c = x.shape
        p = self.patch_size
        x = einops.rearrange(x, "b (p t) c -> b t (p c)", p=p)
        return x

    def unpatchify(self, x):
        b = x.shape[0]
        p = self.patch_size
        x = einops.rearrange(x, "b t (p c) -> b (p t) c", p=p)
        return x

    def forward_features(
        self,
        tokens: torch.Tensor,  # (b, n, d)
        t_start: torch.Tensor,  # (b,) t_start
        t_end: T.Optional[torch.Tensor] = None,  # (b,)
        cfg_scale: T.Optional[torch.Tensor] = None,  # (b,)
        cfg_start_time: T.Optional[torch.Tensor] = None,
        cfg_end_time: T.Optional[torch.Tensor] = None,
        cond: T.Optional[torch.Tensor] = None,  # (b, m, dc)
        cond_drop_mask: torch.Tensor = None,  # (b,)
        attn_backend: T.Optional[str] = None,
        ffn_use_grad_checkpointing: T.Union[bool, int] = False,
        rope_coord_tokens: T.Optional[torch.Tensor] = None,
        rope_coord_cond: T.Optional[torch.Tensor] = None,
        rope_coord_t_start: T.Optional[torch.Tensor] = None,
        rope_coord_t_end: T.Optional[torch.Tensor] = None,
        rope_coord_t_delta: T.Optional[torch.Tensor] = None,
        rope_coord_cfg_scale: T.Optional[torch.Tensor] = None,
        rope_coord_cfg_start_time: T.Optional[torch.Tensor] = None,
        rope_coord_cfg_end_time: T.Optional[torch.Tensor] = None,
        rope_use_grad_checkpointing: bool = False,
        debug: bool = False,
    ) -> T.Dict[str, T.Any]:
        """Run trunk to the post-shared_blocks hidden state.

        This is the extension point for any "build something on top of the
        trunk" use case (e.g. a discriminator). Modality blocks and
        modality_final_layers are NOT run here -- the caller decides what
        to do with the trunk's hidden state.

        Args:
            See ``forward``. Same arguments, same semantics.

        Returns:
            dict with:
                x:                       (b, nl + nc + nt, D_h) hidden state
                                         after all shared_blocks.
                adaln_input:             (b, 6 * D_h) or None — AdaLN modulation
                                         tensor (used by FullSelfDiTBlock).
                rope_coord:              (b, nl + nc + nt, nc) or None — assembled
                                         rope coords for downstream blocks.
                final_layer_cond:        (b, D_h) or None — pre-AdaLN combined time
                                         embedding (consumed by FinalLayerWithRMSNorm).
                num_latent_patch:        int — number of latent positions in x.
                num_cond_token:          int — number of cond positions in x (0 if no cond).
                total_input_cond_tokens: int — number of time-cond positions in x.
        """
        ffn_use_grad_checkpointing = int(ffn_use_grad_checkpointing)

        b, num_latent, dim_latent = tokens.shape
        assert (num_latent, dim_latent) == (
            self.num_latent,
            self.dim_latent,
        ), f"{(num_latent, dim_latent)}, {(self.num_latent, self.dim_latent)}"

        if cond is not None:
            _b, num_cond_token, dim_cond_token = cond.shape
            assert (_b, dim_cond_token) == (b, self.dim_cond_token), f"{cond.shape=}, {b=}, {self.dim_cond_token=}"
        else:
            num_cond_token = 0

        # convert cfg scale
        if cfg_scale is not None:
            cfg_scale = 1 - 1 / torch.clamp(cfg_scale, min=1)  # [0, 1]

        # compute time_delta from t_end and t_start
        t_delta = (t_end - t_start) if (t_end is not None and self.use_time_delta) else None

        # timestep embedding
        all_time_cond_tokens = []  # (num_time_cond_tokens, dim)
        all_time_rope_coords = []  # parallel to all_time_cond_tokens; each (b, num_tokens, nc)
        adaln_input = None  # (b, 6 * d) — for block adaln modulation
        final_layer_cond = None  # (b, d) — pre-adaln embedding for FinalLayer
        for name, arr, is_needed, use_adaln, num_tokens, rope_seg in [
            [
                "time_start",
                t_start,
                self.use_time_start,
                self.use_adaln_time_start,
                self.num_time_start_tokens,
                rope_coord_t_start,
            ],
            [
                "time_end",
                t_end,
                self.use_time_end,
                self.use_adaln_time_end,
                self.num_time_end_tokens,
                rope_coord_t_end,
            ],
            [
                "time_delta",
                t_delta,
                self.use_time_delta,
                self.use_adaln_time_delta,
                self.num_time_delta_tokens,
                rope_coord_t_delta,
            ],
            [
                "cfg_scale",
                cfg_scale,
                self.use_cfg_scale,
                self.use_adaln_cfg_scale,
                self.num_cfg_scale_tokens,
                rope_coord_cfg_scale,
            ],
            [
                "cfg_start_time",
                cfg_start_time,
                self.use_cfg_start_time,
                self.use_adaln_cfg_start_time,
                self.num_cfg_start_time_tokens,
                rope_coord_cfg_start_time,
            ],
            [
                "cfg_end_time",
                cfg_end_time,
                self.use_cfg_end_time,
                self.use_adaln_cfg_end_time,
                self.num_cfg_end_time_tokens,
                rope_coord_cfg_end_time,
            ],
        ]:
            if not is_needed:
                continue
            assert arr is not None  # (b,)
            if not isinstance(arr, torch.Tensor):
                arr = torch.tensor(arr, dtype=torch.float, device=tokens.device)
            arr = arr.expand(b)  # (b,)

            time_cond = self.time_embedder_dict[name](arr)  # (b, d)
            # accumulate pre-adaln embedding for FinalLayer (dim_hidden)
            if final_layer_cond is None:
                final_layer_cond = time_cond  # (b, d)
            else:
                final_layer_cond = final_layer_cond + time_cond  # (b, d)

            if use_adaln:
                # adaln modulation for blocks (6 * dim_hidden)
                if adaln_input is None:
                    adaln_input = self.adaln_mlp_dict[name](time_cond)  # (b, 6 * d)
                else:
                    adaln_input = adaln_input + self.adaln_mlp_dict[name](time_cond)  # (b, 6 * d)

            if num_tokens > 0:
                time_cond = time_cond.unsqueeze(-2).expand(b, num_tokens, time_cond.size(-1))  # (b, num_tokens, d)
                all_time_cond_tokens.append(time_cond)

                # rope coord segment must be explicitly provided when rope is on; no zero-fill fallback
                if self.use_rope:
                    assert rope_seg is not None, (
                        f"use_rope=True but rope coord for time-segment '{name}' was not provided "
                        f"(num_{name}_tokens={num_tokens})"
                    )
                    assert rope_seg.shape == (b, num_tokens, self.rope_dim_coord), (
                        f"rope_coord for '{name}' shape {tuple(rope_seg.shape)} "
                        f"!= expected {(b, num_tokens, self.rope_dim_coord)}"
                    )
                    all_time_rope_coords.append(rope_seg)

        if len(all_time_cond_tokens) == 0:
            all_time_cond_tokens = None
        elif len(all_time_cond_tokens) == 1:
            all_time_cond_tokens = all_time_cond_tokens[0]  # (b, num_tokens, d)
        else:
            all_time_cond_tokens = torch.cat(all_time_cond_tokens, dim=-2)  # (b, num_tokens, d)
        if all_time_cond_tokens is not None:
            assert all_time_cond_tokens.shape == (b, self.total_input_cond_tokens, self.dim_hidden)

            # add positional encoding
            all_time_cond_tokens = all_time_cond_tokens + self.cond_pos_mtx.unsqueeze(0)  # (b, num_tokens, d)

        # conditional token embedding
        if cond is not None and self.dim_cond_token is not None:
            cond = self.cond_embedder(
                cond=cond,  # (b, m, dc)
                train=self.training,
                force_drop_ids=cond_drop_mask,  # (b,)
            )  # (b, m, d)

        # group tokens into latents
        latents = self.patchify(tokens)  # (b, (p * nl), d) -> (b, nl, (p * d))
        latents = self.z_proj(latents)  # (b, nl, d)
        # latents = self.z_proj_ln(latents)

        # positional encoding (only on latent tokens)
        latents = latents + self.pos_mtx.unsqueeze(0)  # (b, n, D_h)

        # concatenate [latent, cond, time_cond] for joint self-attention
        x = [latents]
        if cond is not None:
            x.append(cond)
        if all_time_cond_tokens is not None:
            x.append(all_time_cond_tokens)
        x = torch.cat(x, dim=-2) if len(x) > 1 else x[0]  # (b, nl + nc + nt, d)

        # assemble parallel rope_coord matching x's [latent, cond, time...] layout
        if self.use_rope:
            rope_parts = []
            # latent (always present) -- rope_coord_tokens is required
            assert rope_coord_tokens is not None, "use_rope=True but rope_coord_tokens was not provided"
            assert rope_coord_tokens.shape == (b, self.num_latent_patch, self.rope_dim_coord), (
                f"rope_coord_tokens shape {tuple(rope_coord_tokens.shape)} "
                f"!= expected {(b, self.num_latent_patch, self.rope_dim_coord)}"
            )
            rope_parts.append(rope_coord_tokens.to(dtype=torch.float32))
            # cond -- rope_coord_cond is required when cond is present
            if cond is not None:
                assert rope_coord_cond is not None, "use_rope=True and cond is provided, but rope_coord_cond was not"
                assert rope_coord_cond.shape == (b, num_cond_token, self.rope_dim_coord), (
                    f"rope_coord_cond shape {tuple(rope_coord_cond.shape)} "
                    f"!= expected {(b, num_cond_token, self.rope_dim_coord)}"
                )
                rope_parts.append(rope_coord_cond.to(dtype=torch.float32))
            # time tokens (already collected and validated in the time-tokens loop above)
            rope_parts.extend(all_time_rope_coords)

            rope_coord = torch.cat(rope_parts, dim=-2) if len(rope_parts) > 1 else rope_parts[0]
            assert rope_coord.shape[1] == x.shape[1], (
                f"assembled rope_coord seq_len {rope_coord.shape[1]} != x seq_len {x.shape[1]}"
            )
        else:
            rope_coord = None

        # run shared blocks on the concatenated sequence
        block_idx = 0
        for block in self.shared_blocks:
            x = block(
                x=x,
                t=adaln_input,
                attn_backend=attn_backend,
                ffn_use_grad_checkpointing=block_idx % ffn_use_grad_checkpointing == 0
                if ffn_use_grad_checkpointing > 0
                else False,
                rope_coord=rope_coord,
                rope_use_grad_checkpointing=rope_use_grad_checkpointing,
            )  # (b, nl + nc + nt, d)
            block_idx += 1

        if debug:
            assert x.isfinite().all(), f"shared_blocks output not finite: nan={x.isnan().any()}, inf={x.isinf().any()}"

        return dict(
            x=x,  # (b, nl + nc + nt, D_h)
            adaln_input=adaln_input,  # (b, 6 * D_h) or None
            rope_coord=rope_coord,  # (b, nl + nc + nt, nc) or None
            final_layer_cond=final_layer_cond,  # (b, D_h) or None
            num_latent_patch=self.num_latent_patch,
            num_cond_token=num_cond_token,
            total_input_cond_tokens=self.total_input_cond_tokens,
        )

    def forward(
        self,
        tokens: torch.Tensor,  # (b, n, d)
        t_start: torch.Tensor,  # (b,) t_start
        t_end: T.Optional[torch.Tensor] = None,  # (b,)
        cfg_scale: T.Optional[torch.Tensor] = None,  # (b,)
        cfg_start_time: T.Optional[torch.Tensor] = None,
        cfg_end_time: T.Optional[torch.Tensor] = None,
        cond: T.Optional[torch.Tensor] = None,  # (b, m, dc)
        cond_drop_mask: torch.Tensor = None,  # (b,)  if true, cond will be dropped for that sample
        modality_idxs: T.Optional[T.List[int]] = None,  # None: return all
        attn_backend: T.Optional[str] = None,
        ffn_use_grad_checkpointing: T.Union[bool, int] = False,
        rope_coord_tokens: T.Optional[torch.Tensor] = None,  # (b, num_latent_patch, nc)
        rope_coord_cond: T.Optional[torch.Tensor] = None,  # (b, num_cond,         nc)
        rope_coord_t_start: T.Optional[torch.Tensor] = None,  # (b, num_time_start_tokens, nc)
        rope_coord_t_end: T.Optional[torch.Tensor] = None,
        rope_coord_t_delta: T.Optional[torch.Tensor] = None,
        rope_coord_cfg_scale: T.Optional[torch.Tensor] = None,
        rope_coord_cfg_start_time: T.Optional[torch.Tensor] = None,
        rope_coord_cfg_end_time: T.Optional[torch.Tensor] = None,
        rope_use_grad_checkpointing: bool = False,
        debug: bool = False,
    ) -> T.List[torch.Tensor]:
        """
        Args:
            tokens:
                (b, M_t, D_t)  The tokens representing the shape
            t:
                (b, ) The timestep
            cond:
                (b, M_c, D_c)  The conditional tokens (img patches)
            structural_attn_dicts:
                Unused. Kept for interface compatibility with dit.py.
            cond_drop_mask:
                (b, ) bool, if true, the conditional tokens to be dropped

            attn_backend:
                "xformers"
                "flash"
                "pytorch"
                "jvp_flash": supports efficient jvp in forward (no gradient of jvp)

            ffn_use_grad_checkpointing:
                bool or int. if is int "n", we checkpoint every "n" layers

            rope_coord_tokens:
                (b, num_latent_patch, rope_dim_coord), per-latent rope coords. Required when
                self.use_rope is True; ignored otherwise.
            rope_coord_cond:
                (b, num_cond, rope_dim_coord), per-cond-token rope coords. Required when
                self.use_rope is True AND cond is provided; ignored otherwise.
            rope_coord_t_start, rope_coord_t_end, rope_coord_t_delta,
            rope_coord_cfg_scale, rope_coord_cfg_start_time, rope_coord_cfg_end_time:
                (b, num_<seg>_tokens, rope_dim_coord), per-time-token rope coords for each
                respective segment. Required when self.use_rope is True AND the matching
                num_<seg>_tokens > 0; ignored otherwise. There is no zero-fill fallback --
                the user must explicitly provide a coord for every active segment (pass an
                explicit tensor of zeros if identity rotation is the desired behavior).
            rope_use_grad_checkpointing:
                if True, recompute the rope rotation in backward to save activation memory
                (applied per attention layer).

            All rope_coord_* args are ignored when self.use_rope is False.

        Returns:
            output_velocity:
                (b, M_t, D_o)  output velocity at each point
        """
        ffn_use_grad_checkpointing = int(ffn_use_grad_checkpointing)

        if modality_idxs is None:
            modality_idxs = list(range(self.num_modalities))
        if isinstance(modality_idxs, int):
            modality_idxs = [modality_idxs]

        feats = self.forward_features(
            tokens=tokens,
            t_start=t_start,
            t_end=t_end,
            cfg_scale=cfg_scale,
            cfg_start_time=cfg_start_time,
            cfg_end_time=cfg_end_time,
            cond=cond,
            cond_drop_mask=cond_drop_mask,
            attn_backend=attn_backend,
            ffn_use_grad_checkpointing=ffn_use_grad_checkpointing,
            rope_coord_tokens=rope_coord_tokens,
            rope_coord_cond=rope_coord_cond,
            rope_coord_t_start=rope_coord_t_start,
            rope_coord_t_end=rope_coord_t_end,
            rope_coord_t_delta=rope_coord_t_delta,
            rope_coord_cfg_scale=rope_coord_cfg_scale,
            rope_coord_cfg_start_time=rope_coord_cfg_start_time,
            rope_coord_cfg_end_time=rope_coord_cfg_end_time,
            rope_use_grad_checkpointing=rope_use_grad_checkpointing,
            debug=debug,
        )
        x = feats["x"]  # (b, nl + nc + nt, d)
        adaln_input = feats["adaln_input"]
        rope_coord = feats["rope_coord"]

        # block_idx continues from after the shared_blocks for the
        # ffn_use_grad_checkpointing modulo pattern.
        block_idx = len(self.shared_blocks)

        # modality blocks
        modality_outs = []
        for midx in modality_idxs:
            blocks = self.modality_blocks[midx]  # (num_modality_blocks,)

            modality_out = x
            for block in blocks:
                modality_out = block(
                    x=modality_out,
                    t=adaln_input,
                    attn_backend=attn_backend,
                    ffn_use_grad_checkpointing=block_idx % ffn_use_grad_checkpointing == 0
                    if ffn_use_grad_checkpointing
                    else False,
                    rope_coord=rope_coord,
                    rope_use_grad_checkpointing=rope_use_grad_checkpointing,
                )  # (b, nl + nc + nt, d)
                block_idx += 1

            # final layer
            modality_out = self.modality_final_layers[midx](
                x=modality_out[:, : self.num_latent_patch],  # (b, ml, d)
            )  # (b, ml, (D * p_o))
            # ungroup latents into tokens
            modality_out = self.unpatchify(modality_out)  # (b, M_l, (D * p_o)) -> (b, (p * M_l), D_o)

            modality_outs.append(modality_out)

            if debug:
                assert modality_out.isfinite().all(), (
                    f"modality {midx}, nan: {modality_out.isnan().any()}, inf: {modality_out.isinf().any()}"
                )

        return modality_outs  # list of (num_modalities,) each is (b, ml, dout)

    def forward_with_cfg(
        self,
        tokens: torch.Tensor,  # (b, n, d) already concatenated
        t_start: torch.Tensor,  # (b,) t_start
        t_end: T.Optional[torch.Tensor] = None,  # (b,)
        cfg_scale: T.Optional[torch.Tensor] = None,  # (b,)
        cfg_start_time: T.Optional[torch.Tensor] = None,
        cfg_end_time: T.Optional[torch.Tensor] = None,
        cond: T.Optional[torch.Tensor] = None,  # (b, m, dc)
        cond_drop_mask: torch.Tensor = None,
        modality_idxs: T.Optional[T.List[int]] = None,  # None: return all
        attn_backend: T.Optional[str] = None,
        rope_coord_tokens: T.Optional[torch.Tensor] = None,
        rope_coord_cond: T.Optional[torch.Tensor] = None,
        rope_coord_t_start: T.Optional[torch.Tensor] = None,
        rope_coord_t_end: T.Optional[torch.Tensor] = None,
        rope_coord_t_delta: T.Optional[torch.Tensor] = None,
        rope_coord_cfg_scale: T.Optional[torch.Tensor] = None,
        rope_coord_cfg_start_time: T.Optional[torch.Tensor] = None,
        rope_coord_cfg_end_time: T.Optional[torch.Tensor] = None,
        rope_use_grad_checkpointing: bool = False,
        debug: bool = False,
    ):
        """
        Batches the unconditional forward pass for classifier-free guidance.
        Should only be called if cfg_scale is not input to model.

        Note: `tokens` (and every batch-dim arg, including each `rope_coord_*`) must already
        be pre-doubled to (2b, ...) by the caller. The cond/uncond split is driven by
        `cond_drop_mask = [0]*b + [1]*b`.
        """
        assert not self.use_cfg_scale, f"perhaps a wrong usage"

        # https://github.com/openai/glide-text2im/blob/main/notebooks/text2im.ipynb
        assert tokens.size(0) % 2 == 0
        modality_outs = self.forward(
            tokens=tokens,  # (b, n, d) already concatenated
            t_start=t_start,  # (b,) t_start
            t_end=t_end,  # (b,)
            cfg_scale=cfg_scale,  # (b,)
            cfg_start_time=cfg_start_time,
            cfg_end_time=cfg_end_time,
            cond=cond,
            cond_drop_mask=cond_drop_mask,
            modality_idxs=modality_idxs,  # None: return all
            attn_backend=attn_backend,
            rope_coord_tokens=rope_coord_tokens,
            rope_coord_cond=rope_coord_cond,
            rope_coord_t_start=rope_coord_t_start,
            rope_coord_t_end=rope_coord_t_end,
            rope_coord_t_delta=rope_coord_t_delta,
            rope_coord_cfg_scale=rope_coord_cfg_scale,
            rope_coord_cfg_start_time=rope_coord_cfg_start_time,
            rope_coord_cfg_end_time=rope_coord_cfg_end_time,
            rope_use_grad_checkpointing=rope_use_grad_checkpointing,
            debug=debug,
        )  # list of (num_modalities,), each (b, nl, d)

        for i in range(len(modality_outs)):
            cond_eps, uncond_eps = torch.split(modality_outs[i], len(modality_outs[i]) // 2, dim=0)
            half_eps = uncond_eps + cfg_scale * (cond_eps - uncond_eps)
            eps = torch.cat([half_eps, half_eps], dim=0)
            modality_outs[i] = eps

        return modality_outs  # list of (num_modalities,), each (b, nl, d)

    def initialize_weights(self):
        # Initialize transformer layers:
        def _basic_init(module):
            if isinstance(module, nn.Linear):
                torch.nn.init.xavier_uniform_(module.weight)
                if module.bias is not None:
                    nn.init.constant_(module.bias, 0)

        self.apply(_basic_init)

        # Initialize timestep embedding MLP (linear->silu->linear inside SinusoidalEmbedder):
        for name, embedder in self.time_embedder_dict.items():
            nn.init.normal_(embedder.mlp[0].weight, std=0.02)
            nn.init.normal_(embedder.mlp[2].weight, std=0.02)

        # Initialize adaln mlp (silu -> linear)
        for name, t0_proj in self.adaln_mlp_dict.items():
            nn.init.normal_(t0_proj[1].weight, std=0.02)

        # Initialize cond embedding MLP:
        if self.dim_cond_token is not None:
            nn.init.normal_(self.cond_embedder.y_proj.fc1.weight, std=0.02)
            nn.init.normal_(self.cond_embedder.y_proj.fc2.weight, std=0.02)

        # Zero-out output layers:
        for final_layer in self.modality_final_layers:
            nn.init.constant_(final_layer.linear.weight, 0)
            nn.init.constant_(final_layer.linear.bias, 0)
