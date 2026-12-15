#
# For licensing see accompanying LICENSE file.
# Copyright (C) 2026 Apple Inc. All Rights Reserved.
#
# The file implements the Diffusion Transformer that can take conditioning tokens as input.

import typing as T

import einops
from timm.models.vision_transformer import DropPath, Mlp

import torch
from torch import nn
import torch.nn.functional as F

from lito.models.layers import CrossAttentionLayer, FinalLayer, SelfAttentionLayer
from lito.script_utils import config_utils


def pixart_modulate(x, shift, scale):
    return x * (1 + scale) + shift


class ConditionEmbedder(nn.Module):
    """
    Embeds condition tokens into vector representations. Also handles dropout for classifier-free guidance.
    """

    def __init__(
        self,
        dim_cond_token,
        dim_hidden,
        cond_drop_prob,
    ):
        super().__init__()
        approx_gelu = lambda: nn.GELU(approximate="tanh")
        self.y_proj = Mlp(
            in_features=dim_cond_token,
            hidden_features=dim_hidden,
            out_features=dim_hidden,
            act_layer=approx_gelu,
            drop=0.0,
        )
        self.register_buffer("y_embedding", nn.Parameter(torch.randn(dim_cond_token) / dim_cond_token**0.5))
        self.cond_drop_prob = cond_drop_prob

    def token_drop(
        self,
        cond: torch.Tensor,  # (b, n, d)
        force_drop_ids: torch.Tensor = None,  # (b,) bool, if true, condition will be dropped
    ):
        """
        Drops cond to enable classifier-free guidance.
        """
        if force_drop_ids is None:
            drop_ids = torch.rand(cond.shape[0], device=cond.device) < self.cond_drop_prob  # (b,)
        else:
            drop_ids = force_drop_ids == 1  # (b,)
        cond = torch.where(drop_ids[:, None, None], self.y_embedding, cond)
        return cond  # (b, n, d)

    def forward(
        self,
        cond: torch.Tensor,  # (b, n, d)
        train: bool,
        force_drop_ids: torch.Tensor = None,  # (b,) long, bidxs whose cond should be dropped
    ):
        if train:
            assert cond.shape[-1] == self.y_embedding.shape[-1]
        use_dropout = self.cond_drop_prob > 0
        if (train and use_dropout) or (force_drop_ids is not None):
            cond = self.token_drop(cond, force_drop_ids)
        cond = self.y_proj(cond)
        return cond


class Linear(nn.Linear):
    def reset_parameters(self) -> None:
        torch.nn.init.xavier_uniform_(self.weight)
        if self.bias is not None:
            torch.nn.init.constant_(self.bias, 0)


class SwiGLUFeedForward(nn.Module):
    def __init__(self, dim, hidden_dim, multiple_of=256):
        super().__init__()
        hidden_dim = int(2 * hidden_dim / 3)
        hidden_dim = multiple_of * ((hidden_dim + multiple_of - 1) // multiple_of)

        self.w1 = Linear(dim, hidden_dim, bias=False)
        self.w2 = Linear(hidden_dim, dim, bias=True)
        self.w3 = Linear(dim, hidden_dim, bias=False)

    def forward(self, x):
        return self.w2(F.silu(self.w1(x)) * self.w3(x))


class DiTBlock(nn.Module):
    def __init__(
        self,
        dim_hidden,
        dim_cond_token,
        num_heads,
        mlp_ratio=4.0,
        drop_path=0.0,
        use_rmsnorm=True,
        use_swiglu=False,
        # rope (off by default)
        use_rope: bool = False,
        rope_dim_coord: T.Optional[int] = None,
        rope_freq_bases: T.Optional[T.Union[float, T.List[float]]] = None,
        rope_num_feature_dims: T.Optional[T.Union[int, T.List[int]]] = None,
        **block_kwargs,
    ):
        super().__init__()
        self.dim_hidden = dim_hidden
        self.dim_cond_token = dim_cond_token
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
        self.norm1 = nn.LayerNorm(dim_hidden, elementwise_affine=False, eps=1e-6)

        # add conditional tokens with cross attention
        if self.dim_cond_token is not None:
            self.cross_attn = CrossAttentionLayer(
                dim_q=dim_hidden,
                dim_kv=dim_cond_token,
                dim_qkv=dim_hidden,
                num_heads=num_heads,
                use_rmsnorm=use_rmsnorm,
            )
            self.norm2 = nn.LayerNorm(dim_hidden, elementwise_affine=False, eps=1e-6)

        # to be compatible with lower version pytorch
        approx_gelu = lambda: nn.GELU(approximate="tanh")
        if use_swiglu:
            self.mlp = SwiGLUFeedForward(dim_hidden, int(dim_hidden * mlp_ratio))
        else:
            self.mlp = Mlp(
                in_features=dim_hidden, hidden_features=int(dim_hidden * mlp_ratio), act_layer=approx_gelu, drop=0
            )
        self.drop_path = DropPath(drop_path) if drop_path > 0.0 else nn.Identity()
        self.scale_shift_table = nn.Parameter(torch.randn(6, dim_hidden) / dim_hidden**0.5)

    def _ffn(
        self,
        x,  # (b, n, c)
        gate_mlp,  # (b, 1, c)
        shift_mlp,  # (b, 1, c)
        scale_mlp,  # (b, 1, c)
    ):
        """MLP residual branch, isolated so it can be grad-checkpointed."""
        return x + self.drop_path(gate_mlp * self.mlp(pixart_modulate(x, shift_mlp, scale_mlp)))

    def forward(
        self,
        x,
        y,
        t,
        self_struct_attn_dict=None,
        rope_coord: T.Optional[torch.Tensor] = None,
        rope_use_grad_checkpointing: bool = False,
        ffn_use_grad_checkpointing: bool = False,
        rmsnorm_use_grad_checkpointing: bool = False,
        **kwargs,
    ):
        B, N, C = x.shape

        shift_msa, scale_msa, gate_msa, shift_mlp, scale_mlp, gate_mlp = (
            self.scale_shift_table[None] + t.reshape(B, 6, -1)
        ).chunk(6, dim=1)
        x = x + self.drop_path(
            gate_msa
            * self.attn(
                pixart_modulate(self.norm1(x), shift_msa, scale_msa),
                structural_attn_dict=self_struct_attn_dict,
                rope_coord=rope_coord,
                rope_use_grad_checkpointing=rope_use_grad_checkpointing,
                rmsnorm_use_grad_checkpointing=rmsnorm_use_grad_checkpointing,
            ).reshape(B, N, C)
        )
        if y is not None and self.dim_cond_token is not None:
            x = x + self.cross_attn(x, y, rmsnorm_use_grad_checkpointing=rmsnorm_use_grad_checkpointing)

        x = self.norm2(x)

        if ffn_use_grad_checkpointing:
            x = torch.utils.checkpoint.checkpoint(
                self._ffn,
                x,
                gate_mlp,
                shift_mlp,
                scale_mlp,
                use_reentrant=False,
            )
        else:
            x = self._ffn(x, gate_mlp, shift_mlp, scale_mlp)

        return x


class DiffusionTransformer(nn.Module):
    """
    Velocity decoder that takes (noisy) latents and additional
    conditioning tokens as input, and outputs the estimated velocity.

    The conditioning tokens are attended by the latents with cross attention
    at the beginning of each block.
    """

    def __init__(
        self,
        # timestep embedding
        time_embedder_config,
        num_latent: int,
        dim_latent: int,
        dim_cond_token: int = None,
        patch_size: int = 1,
        cond_drop_prob: float = 0.1,
        init_pos_emb_dim: int = None,
        # block
        num_blocks: int = 28,
        dim_hidden: int = 1152,
        num_self_heads: int = 4,
        drop_path: float = 0.0,
        use_rmsnorm: bool = True,
        use_swiglu: bool = False,
        mlp_ratio: float = 4,
        # positional encoding
        init_positional_encoding: torch.Tensor = None,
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
            init_positional_encoding:
                (num_latent, dim_latent).  if None, it will be set to all 0.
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
        """

        super().__init__()
        self.num_latent = num_latent
        assert num_latent % patch_size == 0, f"num_latent {num_latent} must be divisible by patch_size {patch_size}"
        self.dim_latent = dim_latent
        self.num_latent = num_latent // patch_size
        self.dim_latent_in = dim_latent * patch_size
        self.patch_size = patch_size
        self.dim_hidden = dim_hidden
        self.dim_cond_token = dim_cond_token
        self.dim_output = dim_output if dim_output is not None else dim_latent
        self.learn_positional_encoding = learn_positional_encoding
        self.init_pos_emb_dim = init_pos_emb_dim if init_pos_emb_dim is not None else dim_hidden

        # rope config (plain attributes — saved via constructor config, not state_dict)
        self.use_rope = use_rope
        self.rope_dim_coord = rope_dim_coord
        self.rope_freq_bases = rope_freq_bases
        self.rope_num_feature_dims = rope_num_feature_dims
        if self.use_rope:
            assert rope_dim_coord is not None, "rope_dim_coord required when use_rope=True"
            assert rope_freq_bases is not None, "rope_freq_bases required when use_rope=True"

        # # position encoding for latent
        # if init_positional_encoding is None:
        #     init_positional_encoding = torch.zeros(self.num_latent, self.dim_hidden)
        # assert init_positional_encoding.shape == (self.num_latent, self.dim_hidden)
        # if self.learn_positional_encoding:
        #     self.pos_mtx = torch.nn.Parameter(init_positional_encoding)
        # else:
        #     self.register_buffer('pos_mtx', init_positional_encoding)

        # token projection
        self.z_proj = nn.Linear(self.dim_latent_in, dim_hidden)
        self.z_proj_ln = nn.LayerNorm(dim_hidden, eps=1e-6)

        # positional embedding projection
        if init_pos_emb_dim != dim_hidden:
            self.pos_proj = nn.Linear(self.init_pos_emb_dim, dim_hidden)

        # timestep embedding
        self.time_embedder_config = time_embedder_config
        self.t_embedder = config_utils.instantiate_from_config(self.time_embedder_config)
        self.t_proj = nn.Sequential(
            nn.Linear(self.t_embedder.dim_out, self.dim_hidden, bias=True),
            nn.SiLU(),
            nn.Linear(self.dim_hidden, self.dim_hidden, bias=True),
        )
        self.t0_proj = nn.Sequential(
            nn.SiLU(),
            nn.Linear(self.dim_hidden, 6 * self.dim_hidden, bias=True),
        )

        if self.dim_cond_token is not None:
            # approx_gelu = lambda: nn.GELU(approximate="tanh")
            # self.y_proj = Mlp(
            #     in_features=self.dim_cond_token,
            #     hidden_features=self.dim_hidden,
            #     out_features=self.dim_hidden,
            #     act_layer=approx_gelu,
            #     drop=0.0,
            # )
            self.cond_embedder = ConditionEmbedder(
                dim_cond_token=self.dim_cond_token,
                dim_hidden=self.dim_hidden,
                cond_drop_prob=cond_drop_prob,
            )
            self.dim_cond_block = self.dim_hidden
        else:
            self.dim_cond_block = None

        # DiT blocks
        # self attn on latents, cross attn on cond_tokens
        blocks = []
        for _ in range(num_blocks):
            blck = DiTBlock(
                dim_hidden=self.dim_hidden,
                dim_cond_token=self.dim_cond_block,
                num_heads=num_self_heads,
                mlp_ratio=mlp_ratio,
                drop_path=drop_path,
                use_rmsnorm=use_rmsnorm,
                use_swiglu=use_swiglu,
                use_rope=use_rope,
                rope_dim_coord=rope_dim_coord,
                rope_freq_bases=rope_freq_bases,
                rope_num_feature_dims=rope_num_feature_dims,
            )
            blocks.append(blck)
        self.blocks = torch.nn.ModuleList(blocks)

        # final layer
        self.final_layer = FinalLayer(
            dim_input=self.dim_hidden,
            dim_output=self.dim_output * patch_size,
            dim_cond_feature=self.dim_hidden,
        )

        self.initialize_weights()

    def init_positional_embedding(self, pos_mtx=None):
        if self.learn_positional_encoding:
            if pos_mtx is not None:
                self.pos_mtx = torch.nn.Parameter(pos_mtx, requires_grad=True)
                print(f"Initialized positional encoding with shape {self.pos_mtx.shape}")
            else:
                init_positional_encoding = torch.zeros(self.num_latent, self.dim_hidden)
                self.pos_mtx = torch.nn.Parameter(init_positional_encoding, requires_grad=True)
        else:
            init_positional_encoding = torch.zeros(self.num_latent, self.dim_hidden)
            self.register_buffer("pos_mtx", init_positional_encoding)

    def patchify(self, x):
        bsz, n, c = x.shape
        p = self.patch_size
        x = einops.rearrange(x, "b (p t) c -> b t (p c)", p=p)
        return x

    def unpatchify(self, x):
        bsz = x.shape[0]
        p = self.patch_size
        x = einops.rearrange(x, "b t (p c) -> b (p t) c", p=p)
        return x

    def forward_features(
        self,
        tokens: torch.Tensor,
        t: torch.Tensor,
        cond: torch.Tensor = None,
        structural_attn_dicts: T.List[T.Dict[str, T.Dict[str, T.Any]]] = None,
        cond_drop_ids: torch.Tensor = None,
        cond_use_grad_checkpointing: bool = False,
        ffn_use_grad_checkpointing: T.Union[bool, int] = False,
        rope_coord_tokens: T.Optional[torch.Tensor] = None,
        rope_use_grad_checkpointing: bool = False,
        rmsnorm_use_grad_checkpointing: bool = False,
        debug: bool = False,
    ) -> T.Dict[str, T.Any]:
        """Run the trunk to the pre-final-layer hidden state.

        This is the extension point for any "build something on top of the
        trunk" use case (e.g. a discriminator, a probe). The standard
        ``forward`` is just ``forward_features`` + ``final_layer`` + ``unpatchify``.

        Args:
            See ``forward``. Same arguments, same semantics.

        Returns:
            dict with:
                latents:
                    (b, M_l, D_h) hidden state after all DiTBlocks.
                cond_embedded:
                    (b, M_c, D_h) embedded conditioning, or None if cond is None
                    or self.dim_cond_token is None. This is returned to make sure
                    the discriminator and the generator takes exactly the same
                    conditioning (in case cond_embedder has dropoff or other
                    stochatisity).
                t_proj:
                    (b, D_h) — pre-AdaLN time embedding (consumed by FinalLayer
                    as cond_feature).
                t0:
                    (b, 6 * D_h) — AdaLN modulation tensor (DiTBlock t input).
                rope_coord_tokens:
                    Passthrough of the input rope coords (None if rope is off).
        """
        b, num_latent, dim_latent = tokens.shape
        assert (num_latent, dim_latent) == (
            self.num_latent,
            self.dim_latent,
        ), f"{(num_latent, dim_latent)}, {(self.num_latent, self.dim_latent)}"

        if cond is not None:
            _b, num_cond_token, dim_cond_token = cond.shape
            assert (_b, dim_cond_token) == (b, self.dim_cond_token), f"{cond.shape=}, {b=}, {self.dim_cond_token=}"

        if structural_attn_dicts is not None:
            assert len(structural_attn_dicts) == len(self.blocks)

        if self.use_rope:
            assert rope_coord_tokens is not None, "rope_coord_tokens required when use_rope=True"
            assert rope_coord_tokens.shape == (b, self.num_latent, self.rope_dim_coord), (
                f"rope_coord_tokens shape {tuple(rope_coord_tokens.shape)} "
                f"!= expected {(b, self.num_latent, self.rope_dim_coord)}"
            )

        # timestep embedding
        t_emb = self.t_embedder(t.unsqueeze(-1))
        t_proj = self.t_proj(t_emb)  # (b, D_h)
        t0 = self.t0_proj(t_proj)  # (b, 6 * D_h)

        # conditional token embedding
        if cond is not None and self.dim_cond_token is not None:
            if cond_use_grad_checkpointing:
                cond = torch.utils.checkpoint.checkpoint(
                    self.cond_embedder,
                    cond,
                    self.training,
                    cond_drop_ids,
                    use_reentrant=False,
                )  # (b, num_extra + phpw, d)
            else:
                cond = self.cond_embedder(cond, self.training, force_drop_ids=cond_drop_ids)  # (b, M_c, D_h)

        # group tokens into latents
        if self.patch_size > 1:
            latents = self.patchify(tokens)  # (b, (p * M_l), D_t) -> (b, M_l, (p * D_t))
        else:
            latents = tokens  # (b, M_t, D_t)
        latents = self.z_proj(latents)  # (b, M_l, D_h), M_l = M_t / p
        latents = self.z_proj_ln(latents)

        # positional encoding
        if hasattr(self, "pos_proj"):
            pos_embed = self.pos_proj(self.pos_mtx)
        else:
            pos_embed = self.pos_mtx
        latents = latents + pos_embed.unsqueeze(0)  # (b, M, D_h)
        # a quick hack to support various number of latents
        # latents = latents + pos_embed[:latents.size(1)].unsqueeze(0)  # (b, M, D_h)
        # latents = latents + self.pos_mtx.unsqueeze(0)  # (b, M, D_h)

        # block
        ffn_use_grad_checkpointing = int(ffn_use_grad_checkpointing)
        for i, block in enumerate(self.blocks):
            if structural_attn_dicts is not None:
                self_struct_attn_dict = structural_attn_dicts[i].get("self", None)
            else:
                self_struct_attn_dict = None

            latents = block(
                x=latents,
                y=cond,
                t=t0,
                self_struct_attn_dict=self_struct_attn_dict,
                rope_coord=rope_coord_tokens,
                rope_use_grad_checkpointing=rope_use_grad_checkpointing,
                ffn_use_grad_checkpointing=(i % ffn_use_grad_checkpointing == 0)
                if ffn_use_grad_checkpointing
                else False,
                rmsnorm_use_grad_checkpointing=rmsnorm_use_grad_checkpointing,
            )  # (b, M_l, D_h)

        if debug:
            assert latents.isfinite().all(), f"nan: {latents.isnan().any()}, inf: {latents.isinf().any()}"

        return dict(
            latents=latents,  # (b, M_l, D_h)
            cond_embedded=cond,  # (b, M_c, D_h) or None
            t_proj=t_proj,  # (b, D_h)
            t0=t0,  # (b, 6 * D_h)
            rope_coord_tokens=rope_coord_tokens,
        )

    def forward(
        self,
        tokens: torch.Tensor,
        t: torch.Tensor,
        cond: torch.Tensor = None,
        structural_attn_dicts: T.List[T.Dict[str, T.Dict[str, T.Any]]] = None,
        cond_drop_ids: torch.Tensor = None,
        cond_use_grad_checkpointing: bool = False,
        ffn_use_grad_checkpointing: T.Union[bool, int] = False,
        rope_coord_tokens: T.Optional[torch.Tensor] = None,
        rope_use_grad_checkpointing: bool = False,
        rmsnorm_use_grad_checkpointing: bool = False,
        debug: bool = False,
    ):
        """
        Args:
            tokens:
                (b, M_t, D_t)  The tokens representing the shape
            t:
                (b, ) The timestep
            cond:
                (b, M_c, D_c)  The conditional tokens (img patches)
            structural_attn_dicts:
                a list of dict(str, structural_attn_dict), one for each layer.
                each dict contains
                    cross: list of structural_attn_dict to be used for each layer of cross attention in the block.
                    self: list of structural_attn_dict to be used for each layer of self attention in the block.
            cond_drop_ids:
                (b, )  The ids of the conditional tokens to be dropped
            ffn_use_grad_checkpointing:
                bool or every-n-layers int. Recompute each block's FFN in backward
                to save activation memory (forwarded to ``forward_features``).
            rope_coord_tokens:
                (b, M_l, rope_dim_coord), per-latent-token rope coordinates.
                Required when self.use_rope is True; ignored otherwise.
            rope_use_grad_checkpointing:
                if True, recompute rope rotation in backward to save activation memory.
            rmsnorm_use_grad_checkpointing:
                if True, recompute each block's q/k RMSNorm in backward to save
                activation memory (forwarded to every DiTBlock).

        Returns:
            output_velocity:
                (b, M_t, D_o)  output velocity at each point
        """
        feats = self.forward_features(
            tokens=tokens,
            t=t,
            cond=cond,
            structural_attn_dicts=structural_attn_dicts,
            cond_drop_ids=cond_drop_ids,
            cond_use_grad_checkpointing=cond_use_grad_checkpointing,
            ffn_use_grad_checkpointing=ffn_use_grad_checkpointing,
            rope_coord_tokens=rope_coord_tokens,
            rope_use_grad_checkpointing=rope_use_grad_checkpointing,
            rmsnorm_use_grad_checkpointing=rmsnorm_use_grad_checkpointing,
            debug=debug,
        )

        # final linear layer
        out = self.final_layer(x=feats["latents"], cond_feature=feats["t_proj"])  # (b, M_l, (D * p_o))

        # ungroup latents into tokens
        out = self.unpatchify(out)  # (b, M_l, (D * p_o)) -> (b, (p * M_l), D_o)

        if debug:
            assert out.isfinite().all(), f"nan: {out.isnan().any()}, inf: {out.isinf().any()}"

        return out  # (b, M_t, D_o)

    def forward_with_cfg(
        self,
        tokens: torch.Tensor,
        t: torch.Tensor,
        cond: torch.Tensor = None,
        structural_attn_dicts: T.List[T.Dict[str, T.Dict[str, T.Any]]] = None,
        cfg_scale: float = 1.0,
        cond_drop_ids: torch.Tensor = None,
        rope_coord_tokens: T.Optional[torch.Tensor] = None,
        rope_use_grad_checkpointing: bool = False,
        debug: bool = False,
    ):
        """
        Batches the unconditional forward pass for classifier-free guidance.
        """
        # https://github.com/openai/glide-text2im/blob/main/notebooks/text2im.ipynb
        half = tokens[: len(tokens) // 2]
        combined = torch.cat([half, half], dim=0)

        # Mirror the half/duplicate trick on the rope coord so it stays aligned with `combined`.
        rope_coord_tokens_combined = None
        if rope_coord_tokens is not None:
            rope_half = rope_coord_tokens[: len(rope_coord_tokens) // 2]
            rope_coord_tokens_combined = torch.cat([rope_half, rope_half], dim=0)

        model_out = self.forward(
            combined,
            t,
            cond,
            structural_attn_dicts,
            cond_drop_ids,
            debug,
            rope_coord_tokens=rope_coord_tokens_combined,
            rope_use_grad_checkpointing=rope_use_grad_checkpointing,
        )
        cond_eps, uncond_eps = torch.split(model_out, len(model_out) // 2, dim=0)
        # cond_eps = self.forward(tokens, t, cond, structural_attn_dicts, debug)
        # uncond_eps = self.forward(tokens, t, None, structural_attn_dicts, debug)
        half_eps = uncond_eps + cfg_scale * (cond_eps - uncond_eps)
        eps = torch.cat([half_eps, half_eps], dim=0)
        return eps

    def forward_with_cfg_mode2(
        self,
        tokens: torch.Tensor,  # (b, n, d)
        t: torch.Tensor,  # (b,)
        cond: torch.Tensor = None,  # (b, m, d)
        structural_attn_dicts: T.List[T.Dict[str, T.Dict[str, T.Any]]] = None,
        cfg_scale: float = 1.0,
        cond_drop_ids: torch.Tensor = None,  # kept for signature parity; overwritten below
        cond_use_grad_checkpointing: bool = False,
        ffn_use_grad_checkpointing: T.Union[bool, int] = False,
        rope_coord_tokens: T.Optional[torch.Tensor] = None,
        rope_use_grad_checkpointing: bool = False,
        rmsnorm_use_grad_checkpointing: bool = False,
        debug: bool = False,
    ):
        """
        Compared to forward_with_cfg:
         1. it handles batch in the function itself.
         2. forward_with_cfg evolves two trajectories, one conditioned and the other unconditioned.
           however, in the actual implementation the two trajectories are the same, and is a waste.

        The ``*_use_grad_checkpointing`` flags are forwarded to ``self.forward`` so a
        differentiable, guided rollout (e.g. the e2e sampler) can trade compute for
        activation memory. They have no effect under ``no_grad`` inference.
        """

        b, n, d = tokens.shape

        cond = torch.cat([cond, cond], 0)  # (2b, n, d)
        cond_drop_ids = torch.cat(
            [
                torch.zeros(b, dtype=torch.bool, device=cond.device),
                torch.ones(b, dtype=torch.bool, device=cond.device),
            ],
            0,
        )  #  (2b,)  drop cond_tokens for the second half

        # Duplicate rope coord to (2b, ...) so it stays aligned with the doubled tokens.
        rope_coord_tokens_doubled = (
            torch.cat([rope_coord_tokens, rope_coord_tokens], 0) if rope_coord_tokens is not None else None
        )

        model_out = self.forward(
            tokens=torch.cat([tokens, tokens], 0),  # (2b, n, d)
            t=torch.cat([t, t], dim=0),  # (2b,)
            cond=cond,  # (2b,)  # no dropped
            structural_attn_dicts=structural_attn_dicts,
            cond_drop_ids=cond_drop_ids,
            cond_use_grad_checkpointing=cond_use_grad_checkpointing,
            ffn_use_grad_checkpointing=ffn_use_grad_checkpointing,
            rope_coord_tokens=rope_coord_tokens_doubled,
            rope_use_grad_checkpointing=rope_use_grad_checkpointing,
            rmsnorm_use_grad_checkpointing=rmsnorm_use_grad_checkpointing,
        )  # (2b, n, d)

        cond_eps = model_out[:b]  # (b, n, d)
        uncond_eps = model_out[b:]  # (b, n, d)
        velcity_with_cond = uncond_eps + cfg_scale * (cond_eps - uncond_eps)
        return velcity_with_cond  # (b, n, d)

    def initialize_weights(self):
        # Initialize transformer layers:
        def _basic_init(module):
            if isinstance(module, nn.Linear):
                torch.nn.init.xavier_uniform_(module.weight)
                if module.bias is not None:
                    nn.init.constant_(module.bias, 0)

        self.apply(_basic_init)

        # Initialize timestep embedding MLP:
        nn.init.normal_(self.t_proj[0].weight, std=0.02)
        nn.init.normal_(self.t_proj[2].weight, std=0.02)
        nn.init.normal_(self.t0_proj[1].weight, std=0.02)

        # Initialize cond embedding MLP:
        if self.dim_cond_token is not None:
            nn.init.normal_(self.cond_embedder.y_proj.fc1.weight, std=0.02)
            nn.init.normal_(self.cond_embedder.y_proj.fc2.weight, std=0.02)

            # Zero-out adaLN modulation layers in PixArt blocks:
            for block in self.blocks:
                nn.init.constant_(block.cross_attn.linear_out.weight, 0)
                nn.init.constant_(block.cross_attn.linear_out.bias, 0)

        # Zero-out output layers:
        nn.init.constant_(self.final_layer.linear.weight, 0)
        nn.init.constant_(self.final_layer.linear.bias, 0)
