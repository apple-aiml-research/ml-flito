#
# For licensing see accompanying LICENSE file.
# Copyright (C) 2026 Apple Inc. All Rights Reserved.
#
# The file implements codes to use pretrained dinov2 model.

import copy
import math
import typing as T

import numpy as np

import torch
from torchvision.transforms import Compose, Normalize

from plibs import utils

#: torch.hub spec with the ref PINNED. Without the `:main` suffix,
#: `torch.hub._parse_repo_info` probes `https://github.com/.../tree/main/` with a
#: no-timeout `urlopen` just to learn the default branch name -- *before* it looks
#: at the local cache. Where egress to github.com is dropped rather than refused,
#: that call blocks forever, which is not a hypothetical.
_TORCH_HUB_REPO = "facebookresearch/dinov2:main"


def _load_dinov2_model(model_type: str) -> torch.nn.Module:
    """Load a pretrained DINOv2 model through torch.hub.

    The code comes from the facebookresearch/dinov2 GitHub repo and the weights from Meta's CDN;
    torch.hub caches both (``torch.hub.get_dir()``, by default ``~/.cache/torch/hub``).

    Args:
        model_type:
            DINOv2 hub entrypoint name (e.g. ``"dinov2_vitl14_reg"``).

    Returns:
        A loaded DINOv2 ``nn.Module``.
    """
    # Ref pinned and fork validation skipped so this cannot hang on the default-branch probe.
    return torch.hub.load(_TORCH_HUB_REPO, model_type, pretrained=True, skip_validation=True)


def resize(
    image: torch.Tensor,
    size: T.Union[int, T.Tuple[int, int]],
    antialias: bool = False,
):
    r"""
    Resize image or feature map using bilinear interpolation.

    Args:
        image:
            (b, c, h, w) image or feature map to be resized
        size:
            (2,) target size (h', w') to resize to
        antialias:
            Low-pass filter before sampling. Default False, which is the historical
            behavior and what every existing checkpoint was trained with.

            Only meaningful when DOWNsampling. Passing True while UPsampling is not an
            error but routes through a different kernel whose output differs at float32
            rounding level (~1e-7) for no benefit, which is why
            ``SpatialDinov2.resize_input`` gates it on a dimension actually shrinking
            rather than forwarding the flag blindly.

    Returns:
        (b, c, h', w')
    """

    return torch.nn.functional.interpolate(
        image,
        size=size,
        mode="bilinear",
        align_corners=False,
        antialias=antialias,
    )


def get_dino_tranform():
    """
    Return a torchvision transform callable
    that takes input image tensor (*, c, h, w) [0, 1]
    and output image (*, c, h, w) that can be
    fed to dino as input.
    """
    image_transforms = Compose(
        [
            Normalize(mean=(0.485, 0.456, 0.406), std=(0.229, 0.224, 0.225)),
        ]
    )
    return image_transforms


class SpatialDino(torch.nn.Module):
    """
    Use dinov2 to encode an image as patches.
    Note that dino uses a patch size = 14.
    """

    def __init__(
        self,
        freeze_weights: bool = True,
        model_type: str = "dinov2_vits14",
        learnable_model_type: str = "none",
        learnable_params: T.Dict[str, T.Any] = None,
        use_prenorm_feature: bool = True,  # whether to use dino feature before (True) or after layernorm
        use_prenrom_cls_and_register_feature: bool = False,
        use_prenorm_feature_with_layernorm: bool = False,
        prob_drop_dino: float = 0,  # probability to provide all zero instead of dino feature
        check_dino_output_nograd: bool = True,
        dino_shift: float = None,
        dino_scale: float = None,
        dino_clip_min: float = None,
        dino_clip_max: float = None,
    ):
        super().__init__()
        self.model = _load_dinov2_model(model_type=model_type)
        self.feature_dim = self.model.embed_dim  # output dimension of the model
        self.patch_size = self.model.patch_size
        self.learnable_model_type = learnable_model_type
        self.learnable_params = learnable_params
        self.use_prenorm_feature = use_prenorm_feature
        self.use_prenrom_cls_and_register_feature = use_prenrom_cls_and_register_feature
        self.use_prenorm_feature_with_layernorm = use_prenorm_feature_with_layernorm
        self.prob_drop_dino = prob_drop_dino
        self.check_dino_output_nograd = check_dino_output_nograd

        self.dino_shift = dino_shift
        self.dino_scale = dino_scale
        self.dino_clip_min = dino_clip_min
        self.dino_clip_max = dino_clip_max

        if freeze_weights:
            for param in self.model.parameters():
                param.requires_grad = False

        # create learnable part
        if self.learnable_model_type == "none":
            self.learnable_model = None
        elif self.learnable_model_type == "linear":
            assert self.learnable_params is not None
            assert "out_channels" in self.learnable_params, f"{list(self.learnable_params.keys())=}"
            if "input_types" not in self.learnable_params:
                self.learnable_params["input_types"] = ["rgb"]
            in_channels = 0
            for input_type in self.learnable_params["input_types"]:
                if input_type == "rgb":
                    in_channels += 3
                elif input_type == "xyz_w":
                    in_channels += 3
                elif input_type == "plucker":
                    in_channels += 6
                elif input_type == "hit":
                    in_channels += 1
                else:
                    raise NotImplementedError
            self.learnable_model = torch.nn.Conv2d(
                in_channels=in_channels,
                out_channels=self.learnable_params["out_channels"],
                kernel_size=self.model.patch_size,
                stride=self.model.patch_size,
            )
        else:
            raise NotImplementedError

        if self.use_prenorm_feature_with_layernorm:
            # We need to create learnable parameters for the CLS and register tokens in DINO feature
            n_cls = 1
            if model_type in [
                "dinov2_vits14_reg",
                "dinov2_vitb14_reg",
                "dinov2_vitl14_reg",
                "dinov2_vitg14_reg",
            ]:
                # see https://github.com/facebookresearch/dinov2/blob/b8931f7bf91576930313be2c6d6af376033b35f0/dinov2/hub/backbones.py#L136
                n_reg = 4
            elif model_type in [
                "dinov2_vits14",
                "dinov2_vitb14",
                "dinov2_vitl14",
                "dinov2_vitg14",
            ]:
                n_reg = 0
            else:
                raise NotImplementedError(model_type)

            self.learnable_pad_params = torch.nn.Parameter(
                torch.zeros(n_cls + n_reg, self.learnable_params["out_channels"])
            )

            self.output_flattened = True
        else:
            self.learnable_pad_params = None

            self.output_flattened = False

    def forward(
        self,
        x: torch.Tensor,  # (b, c, h, w)
        xyz_w: torch.Tensor = None,
        plucker: torch.Tensor = None,
        hit: torch.Tensor = None,
    ):
        """
        Spatial dimensions of output will be H // patch_size, W // patch_size.

        Args:
            x (torch.Tensor):
                Images (b, c, h, w). Should be normalized by
                the above transform (created by `get_dino_tranform()`).
                Additionally, h and w should also be a multiple of patch_size.
            xyz_w:
                (b, 3xyz_w, h, w).  xyz_w for individual pixels
            plucker:
                (b, 6, h, w) plucker ray for individual pixels
            hit:
                (b, 1, h, w). hit for individual pixels. float
        Returns:
            feature_map (torch.tensor): (b, c, h // 14, w // 14)
        """
        *b_shape, c, h, w = x.shape

        assert h % self.patch_size == 0, f"Input image height {h} is not a multiple of patch height {self.patch_size}"
        assert w % self.patch_size == 0, f"Input image width {w} is not a multiple of patch width: {self.patch_size}"

        x = x.reshape(-1, c, h, w)
        if xyz_w is not None:
            assert xyz_w.shape == (*b_shape, 3, h, w)
            xyz_w = xyz_w.reshape(-1, 3, h, w)
        if plucker is not None:
            assert plucker.shape == (*b_shape, 6, h, w)
            plucker = plucker.reshape(-1, 6, h, w)
        if hit is not None:
            assert hit.shape == (*b_shape, 1, h, w)
            hit = hit.reshape(-1, 1, h, w)

        ph = h // self.patch_size
        pw = w // self.patch_size

        # dino
        if self.prob_drop_dino < 1e-6 or torch.rand(1).item() >= self.prob_drop_dino:
            # assert sum([p.requires_grad for name, p in self.model.named_parameters() if p is not None]) == 0
            if not self.use_prenorm_feature:
                features = self.model.forward_features(x)["x_norm_patchtokens"]  # (b, h'w', c)
            else:
                features = self.model.forward_features(x)["x_prenorm"]  # (b, #cls + #reg + h'w', c)
                if not self.use_prenrom_cls_and_register_feature:
                    features = features[:, self.model.num_register_tokens + 1 :]  # (b, h'w', c)

                if self.use_prenorm_feature_with_layernorm:
                    features = torch.nn.functional.layer_norm(features, features.shape[-1:])  # (b, h'w', c)

            # clip, shift, scale
            if self.dino_clip_min is not None or self.dino_clip_max is not None:
                features = torch.clamp(
                    features,
                    min=self.dino_clip_min,
                    max=self.dino_clip_max,
                )  # (b, h'w', c)
            if self.dino_shift is not None:
                features = features + self.dino_shift
            if self.dino_scale is not None:
                features = features * self.dino_scale

            if self.check_dino_output_nograd:
                assert not features.requires_grad

            features = features.permute(0, 2, 1)  # (b, c, h'w')
            if not self.use_prenrom_cls_and_register_feature:
                features = features.reshape(*b_shape, self.feature_dim, ph, pw)  # (*b, c, h//ps, w//ps)

        else:
            features = torch.zeros(
                *b_shape,
                self.feature_dim,
                h // self.patch_size,
                w // self.patch_size,
                dtype=x.dtype,
                device=x.device,
            )  # (*b, c, h//ps, w//ps)

        # learnable model
        if self.learnable_model is not None:
            x_input = []
            for input_type in self.learnable_params["input_types"]:
                if input_type == "rgb":
                    x_input.append(x)
                elif input_type == "xyz_w":
                    x_input.append(xyz_w)
                elif input_type == "plucker":
                    x_input.append(plucker)
                elif input_type == "hit":
                    x_input.append(hit)
                else:
                    raise NotImplementedError
            if len(x_input) == 1:
                x_input = x_input[0]
            else:
                x_input = torch.cat(x_input, dim=1)  # (b, d, h, w)
            learnable_feature = self.learnable_model(x_input)  # (b, d, h//ps, w//ps)
            _b, d, _ph, _pw = learnable_feature.shape

            if not self.use_prenrom_cls_and_register_feature:
                assert _ph == features.size(-1), f"{ph=}, {features.shape=}"
                assert _pw == features.size(-2), f"{pw=}, {features.shape=}"
                learnable_feature = learnable_feature.reshape(*b_shape, d, ph, pw)  # (*b, d, ph, pw)
                features = torch.cat([features, learnable_feature], dim=-3)  # (*b, c+d, ph, pw)
            else:
                learnable_feature = learnable_feature.reshape(*b_shape, d, ph * pw)  # (*b, d, ph * pw)

                learnable_padding = self.learnable_pad_params.permute(1, 0).expand(*b_shape, -1, -1)  # (*b, d, #pad)

                # NOTE: the padding should come first as DINOv2 puts CLS/registers before patch features.
                learnable_feature = torch.cat((learnable_padding, learnable_feature), dim=-1)  # (*b, d, #pad + ph * pw)

                features = torch.cat([features, learnable_feature], dim=-2)  # (*b, c+d, #pad + ph * pw)

        return features


class Dinov2(torch.nn.Module):
    """
    Use dinov2 to encode an image as patches.
    Note that dino uses a patch size = 14.
    """

    def __init__(
        self,
        model_type: str = "dinov2_vitl14_reg",
        layer_idxs: T.List[int] = (-1,),
        normalize: bool = False,
    ):
        """
        Args:
            model_type:
                'dinov2_vits14', 'dinov2_vitb14', 'dinov2_vitl14' 'dinov2_vitg14',
                'dinov2_vits14_reg', 'dinov2_vitb14_reg', 'dinov2_vitl14_reg', 'dinov2_vitg14_reg'
            layer_idxs:
                list of int, the index of the layers to get the output.
            normalize:
                bool, whether to normalize individual tokens with the same layernorm.
        """
        super().__init__()

        # load dino
        self.model = _load_dinov2_model(model_type=model_type)

        self.feature_dim = self.model.embed_dim  # output dimension of the model
        self.patch_size = self.model.patch_size
        self.num_layers = len(self.model.blocks)
        self.num_cls_tokens = 1
        self.num_register_tokens = self.model.num_register_tokens
        self.normalize = normalize

        if isinstance(layer_idxs, int):
            layer_idxs = [layer_idxs]

        # make sure layer_idxs is non-negative
        layer_idxs = [l % self.num_layers for l in layer_idxs]
        self.layer_idxs = layer_idxs

        # normalization function
        self.img_transform = get_dino_tranform()

    def get_cls_tokens(
        self,
        x: T.Union[torch.Tensor, T.List[torch.Tensor]],  # (b, seq_len, d)
    ):
        """
        Get the class token from the output tokens.

        Args:
            x:
                (b, seq_len, d) or list of (b, seq_len, d)

        Returns:
            (b, ncls, d) or list of (b, ncls, d)
        """

        if isinstance(x, torch.Tensor):
            return x[:, 0 : self.num_cls_tokens]  # (b, ncls, d)
        else:
            return [arr[:, 0 : self.num_cls_tokens] for arr in x]  # list of (b, ncls, d)

    def get_register_tokens(
        self,
        x: T.Union[torch.Tensor, T.List[torch.Tensor]],
    ):
        """
        Get the register token from the output tokens.

        Args:
            x:
                (b, seq_len, d) or list of (b, seq_len, d)

        Returns:
            (b, num_reg_tokens, d) or list of (b, num_reg_tokens, d)
        """

        if isinstance(x, torch.Tensor):
            return x[:, self.num_cls_tokens : self.num_cls_tokens + self.num_register_tokens]  # (b, n, d)
        else:
            return [
                arr[:, self.num_cls_tokens : self.num_cls_tokens + self.num_register_tokens] for arr in x
            ]  # list of (b, n, d)

    def get_patch_tokens(
        self,
        x: T.Union[torch.Tensor, T.List[torch.Tensor]],
    ):
        """
        Get the patch tokens from the output tokens.

        Args:
            x:
                (b, seq_len, d) or list of (b, seq_len, d)

        Returns:
            (b, num_patches, d) or list of (b, num_patches, d)
        """

        if isinstance(x, torch.Tensor):
            return x[:, (self.num_cls_tokens + self.num_register_tokens) :]  # (b, n, d)
        else:
            return [arr[:, (self.num_cls_tokens + self.num_register_tokens) :] for arr in x]  # list of (b, n, d)

    def forward(
        self,
        premultiplied_rgb: torch.Tensor,  # (b, c, h, w) [0, 1]
    ) -> T.Dict[str, T.Any]:
        """
        Spatial dimensions of output will be H // patch_size, W // patch_size.

        Args:
            premultiplied_rgb:
                (b, c, h, w) [0, 1].  not yet normalized by get_dino_transform.
                Additionally, h and w should also be a multiple of patch_size.
        Returns:
            cls_tokens:
                (num_layer,) list, each is (b, 1, d)
            reg_tokens:
                (num_layer,) list, each is (b, num_reg, d)
            patch_tokens:
                (num_layer,) list, each is (b, num_patches, d)
            ph:
                int, can be used to reshape patch tokens
            pw:
                int, can be used to reshape patch tokens
        """
        *b_shape, c, h, w = premultiplied_rgb.shape
        assert h % self.patch_size == 0, f"Input image height {h} is not a multiple of patch height {self.patch_size}"
        assert w % self.patch_size == 0, f"Input image width {w} is not a multiple of patch width: {self.patch_size}"
        ph = h // self.patch_size
        pw = w // self.patch_size

        x = premultiplied_rgb.reshape(-1, c, h, w)

        # get feature
        with torch.no_grad():
            assert not self.model.bag_of_channels

            # normalize mean and std
            x = self.img_transform(x)  # (b, c, h, w)

            if self.model.chunked_blocks:
                outputs = self.model._get_intermediate_layers_chunked(
                    x, self.layer_idxs
                )  # (num_layer,) list, each is (b, seq_len, d)
            else:
                outputs = self.model._get_intermediate_layers_not_chunked(
                    x, self.layer_idxs
                )  # (num_layer,) list, each is (b, seq_len, d)

            # normalize the mean and std of individual tokens
            # it uses the same layernorm -- this makes all tokens to have the same statistics
            if self.normalize:
                outputs = [self.model.norm(out) for out in outputs]

        cls_tokens = self.get_cls_tokens(outputs)  # (num_layer,) list, each is (b, 1, d)
        reg_tokens = self.get_register_tokens(outputs)  # (num_layer,) list, each is (b, num_reg, d)
        patch_tokens = self.get_patch_tokens(outputs)  # (num_layer,) list, each is (b, num_patches, d)

        return dict(
            cls_tokens=cls_tokens,  # (num_layer,) list, each is (b, 1, d)
            reg_tokens=reg_tokens,  # (num_layer,) list, each is (b, num_reg, d)
            patch_tokens=patch_tokens,  # (num_layer,) list, each is (b, num_patches, d)
            ph=ph,
            pw=pw,
        )


class SpatialDinov2(torch.nn.Module):
    """
    Use dinov2 to encode an image as patches.
    Note that dino uses a patch size = 14.

    Compared to SpatialDino, the class cleans up the complex interface.
    """

    def __init__(
        self,
        model_type: str = "dinov2_vitl14_reg",
        dino_layer_idxs: T.List[int] = (-1,),  # (4, 11, 17, 23),
        dino_normalize_tokens: bool = False,
        dino_normalize_concat_tokens: bool = False,  # only exists for backward compatibility
        dino_use_cls: bool = True,
        dino_use_registers: bool = False,
        learnable_model_type: str = "linear",
        learnable_model_params: T.Dict[str, T.Any] = dict(
            out_channels=1024,
            input_types=("rgb", "alpha"),
            add_layer_norm=True,
        ),
        learnable_model_first_transforms_rgb: bool = False,
        learnable_add_joint_layernorm: bool = False,  # joint layernorm with dino and linear
        width_px: T.Union[int, T.List[int]] = None,  # None: use input image as is
        height_px: T.Union[int, T.List[int]] = None,  # None: use input image as is
        resize_antialias: bool = False,  # False == historical behavior; applied only when shrinking
        append_patch_center_plucker: bool = False,
        append_patch_center_pinhole: bool = False,
    ):
        super().__init__()

        self.width_px = width_px
        self.height_px = height_px
        self.resize_antialias = resize_antialias
        self.append_patch_center_plucker = append_patch_center_plucker
        self.append_patch_center_pinhole = append_patch_center_pinhole

        # load dino
        self.dinov2_model = Dinov2(
            model_type=model_type,
            layer_idxs=dino_layer_idxs,
            normalize=dino_normalize_tokens,
        )
        # make dino in eval and does not require grad
        self.dinov2_model.eval()
        for param in self.dinov2_model.parameters():
            param.requires_grad = False

        self.dino_normalize_concat_tokens = dino_normalize_concat_tokens

        self.dino_use_cls = dino_use_cls
        self.dino_use_registers = dino_use_registers
        self.num_extra_tokens = 0
        if self.dino_use_cls:
            self.num_extra_tokens += self.dinov2_model.num_cls_tokens
        if self.dino_use_registers:
            self.num_extra_tokens += self.dinov2_model.num_register_tokens

        # get learnable model
        self.learnable_model_type = learnable_model_type
        self.learnable_model_params = learnable_model_params
        self.learnable_model_first_transforms_rgb = learnable_model_first_transforms_rgb
        self.learnable_add_joint_layernorm = learnable_add_joint_layernorm
        self.get_learnable_model()

    @property
    def uses_camera(self) -> bool:
        """Whether any enabled feature is camera-derived, so H_c2w / intrinsic are required.

        The authority on this question: the appended patch-center channels and the conv
        branch's ``"plucker"`` input are the only camera consumers, and both live here.
        """
        return bool(
            self.append_patch_center_plucker
            or self.append_patch_center_pinhole
            or "plucker" in tuple((self.learnable_model_params or {}).get("input_types", ()))
        )

    def get_learnable_model(self):
        dim_out_feature = 0

        # create learnable part
        if self.learnable_model_type == "none":
            self.learnable_model = None
        elif self.learnable_model_type == "linear":
            assert self.learnable_model_params is not None
            assert self.learnable_model_params.get("out_channels", None) is not None
            assert self.learnable_model_params.get("input_types", None) is not None
            assert self.learnable_model_params.get("add_layer_norm", None) is not None

            in_channels = 0
            for input_type in self.learnable_model_params["input_types"]:
                if input_type == "rgb":
                    in_channels += 3
                elif input_type == "xyz_w":
                    in_channels += 3
                elif input_type == "plucker":
                    in_channels += 6
                elif input_type == "alpha":
                    in_channels += 1
                else:
                    raise NotImplementedError(input_type)

            self.learnable_model = torch.nn.Conv2d(
                in_channels=in_channels,
                out_channels=self.learnable_model_params["out_channels"],
                kernel_size=self.dinov2_model.patch_size,
                stride=self.dinov2_model.patch_size,
            )

            if self.learnable_model_params["add_layer_norm"]:
                self.learnable_linear_layernorm = torch.nn.LayerNorm(
                    self.learnable_model_params["out_channels"],
                    eps=1e-6,
                )
            else:
                self.learnable_linear_layernorm = None

            dim_out_feature = self.learnable_model_params["out_channels"]
        else:
            raise NotImplementedError

        if self.append_patch_center_pinhole:
            dim_out_feature += 3
        if self.append_patch_center_plucker:
            dim_out_feature += 6

        # learn padding
        if self.num_extra_tokens > 0 and dim_out_feature > 0:
            self.learnable_paddings = torch.nn.Parameter(
                torch.zeros(self.num_extra_tokens, dim_out_feature)
            )  # (num_extra_tokens, d)
        else:
            self.learnable_paddings = None

        # joint layernorm
        if self.learnable_add_joint_layernorm:
            dim_dino = self.dinov2_model.feature_dim * len(self.dinov2_model.layer_idxs)
            self.learnable_joint_layernorm = torch.nn.LayerNorm(
                dim_dino + dim_out_feature,
                eps=1e-6,
            )
        else:
            self.learnable_joint_layernorm = None

        # dino transform for premultiplied rgb
        if self.learnable_model_first_transforms_rgb:
            self.dino_img_transform = get_dino_tranform()
        else:
            self.dino_img_transform = None

    def _forward_learnable_model(
        self,
        b: int,
        ph: int,
        pw: int,
        premultiplied_rgb: torch.Tensor,  # (b, 3rgb, h, w)
        xyz_w: torch.Tensor = None,
        plucker: torch.Tensor = None,
        alpha: torch.Tensor = None,
    ):
        assert self.learnable_model is not None

        # construct input
        x_input = []
        for input_type in self.learnable_model_params["input_types"]:
            if input_type == "rgb":
                if self.learnable_model_first_transforms_rgb:
                    assert self.dino_img_transform is not None
                    x_input.append(self.dino_img_transform(premultiplied_rgb))
                else:
                    x_input.append(premultiplied_rgb)
            elif input_type == "xyz_w":
                x_input.append(xyz_w)
            elif input_type == "plucker":
                x_input.append(plucker)
            elif input_type == "alpha":
                x_input.append(alpha)
            else:
                raise NotImplementedError
        x_input = torch.cat(x_input, dim=1) if len(x_input) > 1 else x_input[0]  # (b, d, h, w)

        if self.learnable_model_type == "linear":
            x_input = self.learnable_model(x_input)  # (b, d, ph, pw)
            _b, d, _ph, _pw = x_input.shape
            assert _ph == ph, f"{_ph} != {ph}"
            assert _pw == pw, f"{_pw} != {pw}"

            if self.learnable_linear_layernorm is not None:
                x_input = self.learnable_linear_layernorm(
                    x_input.permute(0, 2, 3, 1)  # (b, ph, pw, d)
                ).permute(0, 3, 1, 2)  # (b, d, ph, pw)

        else:
            raise NotImplementedError

        x_input = x_input.reshape(b, d, ph * pw).permute(0, 2, 1)  # (b, phpw, d)

        return x_input  # (b, num_extra+ phpw, d)

    def resize_input(
        self,
        premultiplied_rgb: torch.Tensor,  # (b, 3rgb, h, w)
        xyz_w: torch.Tensor = None,
        plucker: torch.Tensor = None,
        alpha: torch.Tensor = None,
        intrinsic: torch.Tensor = None,  # (b, 3, 3)
    ):
        """
        Resize the input to target resolution.

        The target is this encoder's own ``width_px`` / ``height_px``, not a property of
        the input, which is what lets several models consume one batch at different
        resolutions. ``None`` means "take the input as is".

        With a LIST of resolutions, training samples one uniformly; evaluation picks the
        closest one at or above the input, so no detail the caller supplied is thrown
        away, and inference is deterministic. When every option is smaller than the
        input, the largest is used -- some loss is then unavoidable.

        ``resize_antialias`` is applied only when a dimension actually shrinks; see the
        gate below for why.

        Args:
            premultiplied_rgb:
                (b, 3rgb, h, w) [0, 1].  Not yet normalized.  should be premultiplied!
            xyz_w:
                (b, 3xyz_w, h, w).  xyz_w for individual pixels
            plucker:
                (b, 6, h, w) plucker ray for individual pixels
            alpha:
                (b, 1, h, w). alpha for individual pixels. float. [0, 1]
            intrinsic:
                (b, 3, 3) camera intrinsic at the resolution of h and w

        Returns:
            dict of key -> (b, c, target_height_px, target_width_px)
        """

        b, _3rgb, h, w = premultiplied_rgb.shape

        width_px = copy.deepcopy(self.width_px)
        height_px = copy.deepcopy(self.height_px)

        if width_px is None:
            width_px = w
        if height_px is None:
            height_px = h

        if isinstance(width_px, int):
            width_px = [width_px]
        if isinstance(height_px, int):
            height_px = [height_px]

        assert len(width_px) == len(height_px)

        if self.training:
            target_width_px = np.random.choice(width_px).item()
            target_height_px = np.random.choice(height_px).item()
        else:
            # Closest resolution AT OR ABOVE the input, so the encoder never throws away
            # detail it was handed. For h=300 against [252, 518, 1036] that is 518 -- an
            # upsample -- in preference to 252, which would discard information the
            # dataloader already paid to deliver.
            #
            # Indices must come from the ORIGINAL list. This used to `argmin` over a
            # FILTERED list (`[_h - h for _h in height_px if _h >= h]`) and index the
            # unfiltered one with the result, so h=300 picked 252 and h=600 picked 252 --
            # correct only when the first entry happened to be eligible, silent otherwise.
            eligible = [i for i, _h in enumerate(height_px) if _h >= h]
            if eligible:
                idx = min(eligible, key=lambda i: height_px[i] - h)
            else:
                # Every option is below the input, so some loss is unavoidable; the
                # largest loses the least.
                idx = max(range(len(height_px)), key=lambda i: height_px[i])
            target_width_px = width_px[idx]
            target_height_px = height_px[idx]

        # Antialiasing is a DOWNsampling tool: it low-pass filters to stop detail the
        # target grid cannot represent from folding back as aliases. Upsampling has no
        # such detail to lose, and asking for it there routes through a different kernel
        # that perturbs the result by ~1e-7 for nothing. So it is gated on actually
        # shrinking a dimension -- which also means a config can set
        # `cond_resize_antialias: true` once and have it apply only where it helps,
        # rather than needing to know which way each generator's resize goes.
        antialias = self.resize_antialias and (target_height_px < h or target_width_px < w)

        out_dict = dict()
        for key, arr in [
            ["premultiplied_rgb", premultiplied_rgb],
            ["xyz_w", xyz_w],
            ["plucker", plucker],
            ["alpha", alpha],
        ]:
            if arr is None:
                out_dict[key] = None
            elif target_height_px == h and target_width_px == w:
                out_dict[key] = arr
            else:
                arr = resize(
                    image=arr,  # (b, c, h, w)
                    size=(target_height_px, target_width_px),
                    antialias=antialias,  # gated above: downsampling only
                )  # (b, c, h', w')
                out_dict[key] = arr

        # handle intrinsic
        if intrinsic is not None:
            if target_height_px == h and target_width_px == w:
                new_intrinsic = intrinsic
            else:
                new_intrinsic = intrinsic.clone()
                sx = target_width_px / w
                sy = target_height_px / h
                new_intrinsic[..., 0, :] = new_intrinsic[..., 0, :] * sx
                new_intrinsic[..., 1, :] = new_intrinsic[..., 1, :] * sy
            out_dict["intrinsic"] = new_intrinsic
        else:
            out_dict["intrinsic"] = None

        return out_dict

    def compute_patch_center_plucker(
        self,
        H_c2w: torch.Tensor,  # (b, 4, 4)
        intrinsic: torch.Tensor,  # (b, 3, 3)
        feature_map_width_px: int,
        feature_map_height_px: int,
        patch_size: int,
        device: torch.device,
    ):
        """
        Compute patch center's plucker and pinhole_xyz_w.

        Args:
            feature_map_width_px:
                feature map's width
            patch_size:
                how many pixels form a patch when the feature map was constructed.

        """

        b = H_c2w.size(0)
        wp = feature_map_width_px
        hp = feature_map_height_px

        # get the uv of the patch centers
        us = torch.arange(wp, dtype=torch.float, device=device)  # (wp,)
        vs = torch.arange(hp, dtype=torch.float, device=device)  # (hp,)
        us = us * patch_size + 0.5 * patch_size  # this accounts for pixel center at x.5
        vs = vs * patch_size + 0.5 * patch_size  # this accounts for pixel center at x.5
        U, V = torch.meshgrid(us, vs, indexing="xy")  # (hp, wp)
        uv = torch.stack([U, V], dim=-1)  # (hp, wp, 2uv)

        # compute ray direction and ray origin of the patch centers
        ro_w, rd_w = utils.generate_camera_rays_from_uv(
            cam_poses=H_c2w,  # (b, 4, 4)
            intrinsics=intrinsic,  # (b, 3, 3)
            uv=uv.expand(b, hp, wp, 2),  # (b, hp, wp, 2uv)
            use_quick_inv_intrinsic=True,
            normalize_ray_direction=True,
            device=device,
        )  # (b, hp, wp, 3xyz)

        # compute ray embedding
        plucker = utils.get_plucker_representation(
            ray_origin=ro_w,  # (b, hp, wp, 3xyz)
            ray_direction=rd_w,  # (b, hp, wp, 3xyz)
        )  # (b, hp, wp, 6)

        return dict(
            plucker=plucker,  # (b, hp, wp, 6)
            ray_origin_w=ro_w,  # (b, hp, wp, 3xyz)
            ray_direction_w=rd_w,  # (b, hp, wp, 3xyz)  normalized
        )

    def forward(
        self,
        premultiplied_rgb: torch.Tensor,  # (b, 3rgb, h, w)
        xyz_w: torch.Tensor = None,
        plucker: torch.Tensor = None,
        alpha: torch.Tensor = None,
        H_c2w: torch.Tensor = None,  # (b, 4, 4)
        intrinsic: torch.Tensor = None,  # (b, 3, 3)
        drop_camera: torch.Tensor = None,  # broadcastable to b_shape, bool
        use_grad_checkpointing: bool = False,
    ) -> T.Dict[str, T.Any]:
        """
        Args:
            premultiplied_rgb:
                (b, 3rgb, h, w) [0, 1].  Not yet normalized.  should be premultiplied!
            xyz_w:
                (b, 3xyz_w, h, w).  xyz_w for individual pixels
            plucker:
                (b, 6, h, w) plucker ray for individual pixels
            alpha:
                (b, 1, h, w). alpha for individual pixels. float. [0, 1]
            H_c2w:
                (b, 4, 4) camera pose in the world coordinate
            intrinsic:
                (b, 3, 3) camera intrinsic (at the resolution of premultiplied_rgb)
            drop_camera:
                bool tensor broadcastable to the leading batch dims, True where every
                camera-derived feature (`plucker` input and the appended patch-center
                ray channels) should be zeroed out for that element.  None drops
                nothing.  Broadcasting follows `Tensor.expand`, so pass (b, 1) to drop
                a whole sample across all of its q views -- which is what conditioning
                dropout wants, so the model never sees a sample with the camera
                available for some views but not others.
                Note `ray_info` in the returned dict is NOT masked: it is the true
                geometry, kept intact for debugging and downstream geometric use.

        Returns:
            out_tokens:
                (b, num_extra_tokens + ph * pw, d)
            ph:
                int
            pw:
                int
            num_extra_tokens:
                int
        """
        *b_shape, c, h, w = premultiplied_rgb.shape
        b = math.prod(b_shape)
        premultiplied_rgb = premultiplied_rgb.reshape(-1, c, h, w)
        if xyz_w is not None:
            assert xyz_w.shape == (*b_shape, 3, h, w)
            xyz_w = xyz_w.reshape(-1, 3, h, w)
        if plucker is not None:
            assert plucker.shape == (*b_shape, 6, h, w)
            plucker = plucker.reshape(-1, 6, h, w)
        if alpha is not None:
            assert alpha.shape == (*b_shape, 1, h, w)
            alpha = alpha.reshape(-1, 1, h, w)

        # Flatten the drop mask the same way as the inputs so it lines up with the
        # (b, ...) working shape used from here on.
        if drop_camera is not None:
            assert drop_camera.dtype == torch.bool, drop_camera.dtype
            keep_camera = (~drop_camera).expand(*b_shape).reshape(b)  # (b,) bool
        else:
            keep_camera = None

        # Does the conv branch want a per-pixel plucker we have to build ourselves?
        # A caller-supplied `plucker` wins, so this stays an "if not given" fallback.
        build_pixel_plucker = (
            self.learnable_model is not None
            and "plucker" in self.learnable_model_params["input_types"]
            and plucker is None
        )

        if self.append_patch_center_plucker or self.append_patch_center_pinhole or build_pixel_plucker:
            assert H_c2w is not None and H_c2w.shape == (*b_shape, 4, 4)
            assert intrinsic is not None and intrinsic.shape == (*b_shape, 3, 3)
            H_c2w = H_c2w.reshape(b, 4, 4)
            intrinsic = intrinsic.reshape(b, 3, 3)

        if self.width_px is not None or self.height_px is not None:
            with torch.autocast(device_type=premultiplied_rgb.device.type, enabled=False):
                idict = self.resize_input(
                    premultiplied_rgb=premultiplied_rgb,
                    xyz_w=xyz_w,
                    plucker=plucker,
                    alpha=alpha,
                    intrinsic=intrinsic,
                )
            premultiplied_rgb = idict["premultiplied_rgb"]  # (b, 3, h, w)
            xyz_w = idict["xyz_w"]  # (b, 3, h, w)
            plucker = idict["plucker"]  # (b, 6, h, w)
            alpha = idict["alpha"]  # (b, 1, h, w)
            intrinsic = idict["intrinsic"]  # (b, 3, 3) after resizing

        # Everything below works at the RESIZED resolution, which is not h, w.
        rh, rw = premultiplied_rgb.shape[-2], premultiplied_rgb.shape[-1]

        # Built here, after the resize, rather than by the caller: the rays then come
        # from the RESCALED intrinsic on the target grid, which is exact. Handing in a
        # full-resolution plucker instead would send it through `resize_input`'s
        # bilinear, and interpolating rays is not the same as computing them -- the
        # direction half loses unit norm and the moment half stops being that ray's
        # moment. It also matches how the patch-center rays below are built.
        if build_pixel_plucker:
            with torch.autocast(device_type=H_c2w.device.type, enabled=False):
                ro, rd = utils.generate_camera_rays(
                    cam_poses=H_c2w.float(),  # (b, 4, 4)
                    intrinsics=intrinsic.float(),  # (b, 3, 3) resized
                    width_px=rw,
                    height_px=rh,
                    use_quick_inv_intrinsic=True,
                    normalize_ray_direction=True,
                )  # (b, rh, rw, 3xyz)
                plucker = utils.get_plucker_representation(
                    ray_origin=ro,  # (b, rh, rw, 3xyz)
                    ray_direction=rd,  # (b, rh, rw, 3xyz)
                )  # (b, rh, rw, 6)
                plucker = plucker.permute(0, 3, 1, 2)  # (b, 6, rh, rw)

        # `torch.where` rather than a multiply: a multiply would turn a non-finite
        # plucker into nan (nan * 0 == nan) instead of masking it, so an upstream
        # degenerate camera would silently poison the whole conv branch.
        if keep_camera is not None and plucker is not None:
            plucker = torch.where(
                keep_camera.reshape(b, 1, 1, 1),  # (b, 1, 1, 1)
                plucker,  # (b, 6, h, w)
                torch.zeros_like(plucker),  # (b, 6, h, w)
            )  # (b, 6, h, w)

        # dino
        with torch.no_grad():
            # # debug
            # assert not self.dinov2_model.training
            # for name, param in self.dinov2_model.named_parameters():
            #     assert not param.requires_grad, f"{name} requires grad"
            # # end debug

            dino_out_dict = self.dinov2_model(premultiplied_rgb=premultiplied_rgb)
            ph = dino_out_dict["ph"]
            pw = dino_out_dict["pw"]

            out_feature = []
            # the order is important (affects padding order below)
            if self.dino_use_cls:
                out_feature.append(
                    torch.cat(dino_out_dict["cls_tokens"], dim=-1)  # (num_layer,) list, each is (b, 1, d)
                    if len(dino_out_dict["cls_tokens"]) > 1
                    else dino_out_dict["cls_tokens"][0]
                )  # (b, 1, d)
            if self.dino_use_registers:
                out_feature.append(
                    torch.cat(dino_out_dict["reg_tokens"], dim=-1)  # (num_layer,) list, each is (b, num_reg, d)
                    if len(dino_out_dict["reg_tokens"]) > 1
                    else dino_out_dict["reg_tokens"][0]
                )  # (b, num_reg, d)
            out_feature.append(
                torch.cat(dino_out_dict["patch_tokens"], dim=-1)  # (num_layer,) list, each is (b, num_patch, d)
                if len(dino_out_dict["patch_tokens"]) > 1
                else dino_out_dict["patch_tokens"][0]
            )  # (b, num_patch, d)

            out_feature = (
                torch.cat(
                    out_feature,
                    dim=-2,
                )
                if len(out_feature) > 1
                else out_feature[0]
            )  # (b, num_extra+num_patches, d)
            del dino_out_dict

            if self.dino_normalize_concat_tokens:
                out_feature = torch.nn.functional.layer_norm(
                    out_feature,
                    out_feature.shape[-1:],
                )  # (b, num_extra+num_patches, d)

        # learnable model
        additional_features = []
        if self.learnable_model is not None:
            if not use_grad_checkpointing:
                out_learnable = self._forward_learnable_model(
                    b=b,
                    ph=ph,
                    pw=pw,
                    premultiplied_rgb=premultiplied_rgb,
                    xyz_w=xyz_w,
                    plucker=plucker,
                    alpha=alpha,
                )  # (b, phpw, d)
            else:
                out_learnable = torch.utils.checkpoint.checkpoint(
                    self._forward_learnable_model,
                    b,
                    ph,
                    pw,
                    premultiplied_rgb,
                    xyz_w,
                    plucker,
                    alpha,
                    use_reentrant=False,
                )  # (b, phpw, d)

            # concat along feature dimension
            additional_features.append(out_learnable)  # (b, phpw, d)

        if self.append_patch_center_plucker or self.append_patch_center_pinhole:
            with torch.autocast(device_type=H_c2w.device.type, enabled=False):
                ray_info = self.compute_patch_center_plucker(
                    H_c2w=H_c2w.float(),  # (b, 4, 4)
                    intrinsic=intrinsic.float(),  # (b, 3, 3) resized
                    feature_map_width_px=pw,
                    feature_map_height_px=ph,
                    patch_size=self.dinov2_model.patch_size,
                    device=out_feature.device,
                )  # (b, ph, pw, d)

            ray_embedding = []
            if self.append_patch_center_pinhole:
                ray_embedding.append(ray_info["ray_origin_w"].reshape(b, ph * pw, 3))
            if self.append_patch_center_plucker:
                ray_embedding.append(ray_info["plucker"].reshape(b, ph * pw, 6))
            ray_embedding = (
                torch.cat(
                    ray_embedding,
                    dim=-1,
                )
                if len(ray_embedding) > 1
                else ray_embedding[0]
            )  # (b, phpw, d)
            if keep_camera is not None:
                ray_embedding = torch.where(
                    keep_camera.reshape(b, 1, 1),  # (b, 1, 1)
                    ray_embedding,  # (b, phpw, d_ray)
                    torch.zeros_like(ray_embedding),  # (b, phpw, d_ray)
                )  # (b, phpw, d_ray)
            additional_features.append(ray_embedding)

            # reshape back to (*, ph, pw, d)
            for key in ["plucker", "ray_origin_w", "ray_direction_w"]:
                ray_info[key] = ray_info[key].reshape(*b_shape, ph, pw, ray_info[key].size(-1))
        else:
            ray_info = None

        if len(additional_features) > 0:
            additional_features = torch.cat(
                additional_features,
                dim=-1,
            )  # (b, phpw, d)

            if self.learnable_paddings is not None:
                additional_features = torch.cat(
                    [
                        self.learnable_paddings.expand(b, self.num_extra_tokens, -1),  # (b, n, d)
                        additional_features,  # (b, phpw, d)
                    ],
                    dim=1,
                )  # (b, num_extra+ phpw, d)

            out_feature = torch.cat(
                [
                    out_feature,  # (b, num_extra+num_patches, d)
                    additional_features,  # (b, num_extra+ phpw, d')
                ],
                dim=-1,
            )  # (b, num_extra+ phpw, d + d')

        if self.learnable_joint_layernorm is not None:
            out_feature = self.learnable_joint_layernorm(out_feature)  # (b, num_extra+ phpw, d)

        out_dict = dict(
            out_tokens=out_feature.reshape(*b_shape, *out_feature.shape[1:]),  # (*b, num_extra + phpw, d)
            ph=ph,
            pw=pw,
            num_extra_tokens=self.num_extra_tokens,
            ray_info=ray_info,  # (*b, ph, pw, d)
        )
        return out_dict
