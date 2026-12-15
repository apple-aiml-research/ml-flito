#
# For licensing see accompanying LICENSE file.
# Copyright (C) 2026 Apple Inc. All Rights Reserved.
#
# Frozen feature extractors for FD-style losses ("judges" in FD-Loss
# terminology). Provides a flat registry: each canonical short name maps to
# one specific encoder configuration. Multi-layer variants are registered
# explicitly — there is no name parsing or kwarg-based override layer.
#
# Default settings for the 6 paper modes match FD-Loss's evaluation setup
# exactly (timm name, target_size, mean/std from ``pretrained_cfg``, pool
# semantics). Variable input resolutions are supported — every encoder
# resizes to its model's target_size internally before forwarding.
#
# To add a new encoder configuration (single- or multi-layer), register a
# builder under a fresh canonical name. There is no implicit promotion from
# a family name to a multi-layer variant.
#
# Usage::
#
#     from lito.models.feature_encoders import build_feature_encoder
#
#     enc = build_feature_encoder("dinov2_vitl14")             # last-layer CLS, target_size 256
#     out = enc(images)                                         # [(B, 1024)]
#
#     enc = build_feature_encoder("dinov2_vitl14_4_11_17_23")  # multi-layer
#     out = enc(images)                                         # [(B, 1024)] * 4
#
#     enc = build_feature_encoder("siglip_so400m")              # attn_pool by default
#
# Currently registered names::
#
#     inception, convnext_v2_base,
#     dinov2_vitl14, dinov2_vitl14_4_11_17_23,
#     mae_vitl16, mae_vitl16_5_11_17_23,
#     siglip_so400m, siglip_so400m_6_13_19_26,
#     clip_vitl14, clip_vitl14_5_11_17_23, clip_vitl14_proj,

import logging
import typing as T

import torch
from torch import nn
import torch.nn.functional as F

from lito.models.inception_v3 import load_inception

_LOGGER = logging.getLogger(__name__)


def _create_timm_model_from_hf(timm_name: str, is_vit: bool, num_classes: int = 0) -> nn.Module:
    """Build a timm model with its pretrained weights, downloaded from the HuggingFace Hub (``timm/*``).

    ``timm.create_model(timm_name, pretrained=True, num_classes=0)`` with
    ``dynamic_img_size=True, dynamic_img_pad=True`` added for ViT (and a
    ``TypeError`` fallback for older timm versions that don't accept those
    kwargs). timm caches the download in the HuggingFace cache.

    ``num_classes`` is 0 for every FEATURE encoder (no classifier head, so
    ``forward_features`` + pool is the whole model). A nonzero value keeps the
    checkpoint's own head, which is what CLIP's visual PROJECTION is -- see
    ``_TimmCLIPProjEncoder``.
    """
    import timm  # noqa: PLC0415  # lazy: timm imported only when an encoder is built

    kwargs = dict(pretrained=True, num_classes=num_classes)
    if is_vit:
        try:
            return timm.create_model(timm_name, dynamic_img_size=True, dynamic_img_pad=True, **kwargs)
        except TypeError:
            return timm.create_model(timm_name, **kwargs)
    return timm.create_model(timm_name, **kwargs)


# -----------------------------------------------------------------------------
# Base class
# -----------------------------------------------------------------------------


class FeatureEncoder(nn.Module):
    """Base class for frozen feature extractors used as FD judges.

    Subclasses must set the following attributes in ``__init__``:
      - ``name`` (str): full canonical name (e.g. ``"dinov2_vitl14_4_11_17_23"``).
      - ``family_name`` (str): family-only name without any layer-index suffix
        (e.g. ``"dinov2_vitl14"``). Useful as a stable prefix for per-layer
        logging keys downstream.
      - ``num_layers`` (int): number of features the encoder emits per call.
        ``1`` for single-layer encoders; ``K`` for multi-layer ViT encoders.
      - ``feat_dim`` (int): per-layer feature dim. ``D`` regardless of
        ``num_layers``. The full output across all layers is
        ``num_layers * feat_dim`` floats per sample (logically), but is
        returned as a list rather than concatenated.
      - ``target_size`` (int): the resolution every input image is resized to
        before forwarding.
      - ``pool`` (str): the pool actually being used (post-resolution).

    Subclasses must implement ``forward(images)`` taking ``(B, 3, H, W)`` floats
    in ``[0, 1]`` (any ``H`` / ``W``) and returning a ``List[Tensor]`` of
    length ``num_layers``, each of shape ``(B, feat_dim)``. Single-layer
    encoders return a list of length 1.

    The base class freezes parameters and forces eval mode at construction;
    ``train()`` is overridden to be a no-op so downstream wrappers (DDP,
    Lightning) can't accidentally flip the encoder back to train mode.
    """

    name: str
    family_name: str
    num_layers: int
    feat_dim: int
    target_size: int
    pool: str

    def forward(
        self,
        images: torch.Tensor,  # (b, 3, h, w) in [0, 1]
    ) -> T.List[torch.Tensor]:
        """Extract per-layer pooled features from an image batch.

        This is the abstract signature; concrete subclasses implement it.
        Defined here so IDEs / type-checkers can resolve ``encoder(images)``
        without descending into a specific subclass.

        Args:
            images:
                (b, 3, h, w), pixel values in ``[0, 1]``. Any ``h`` / ``w``
                is accepted; subclasses resize internally to
                ``self.target_size`` before feeding the underlying network.

        Returns:
            ``List[Tensor]`` of length ``self.num_layers``. Each element has
            shape ``(b, self.feat_dim)`` and is detached from the underlying
            model's preprocessing (i.e. only the input ``images`` carry grad).
            Single-layer encoders return a list of length 1.
        """
        raise NotImplementedError("subclasses must implement forward")

    def train(self, mode: bool = True):
        """Override that keeps the encoder permanently in eval mode.

        Calling ``.train()`` (whether explicitly or implicitly via
        ``parent_module.train()`` propagation) is a no-op on the encoder.
        Frozen feature extractors should never run in train mode (BatchNorm
        and Dropout layers would update their running stats / sample noise),
        so we override to ignore the requested mode and call
        ``super().train(False)`` unconditionally.

        Args:
            mode: ignored.

        Returns:
            ``self``.
        """
        return super().train(False)


# -----------------------------------------------------------------------------
# Registry + dispatcher
# -----------------------------------------------------------------------------


_REGISTRY: T.Dict[str, T.Callable[..., FeatureEncoder]] = {}


def register_feature_encoder(name: str) -> T.Callable[[T.Callable], T.Callable]:
    """Decorator that registers a builder under ``name``.

    The decorated function should have signature ``builder() -> FeatureEncoder``.
    Each registered builder hard-codes the encoder's full configuration
    (timm name, target_size, pool, layers).

    Encoders are constructed on CPU; the caller is expected to call
    ``.to(device)`` on the result.
    """

    def deco(builder):
        if name in _REGISTRY:
            raise ValueError(f"feature_encoder {name!r} is already registered")
        _REGISTRY[name] = builder
        return builder

    return deco


def build_feature_encoder(name: str) -> FeatureEncoder:
    """Construct a frozen feature encoder by canonical short name.

    ``name`` must be a key in the registry — there is no name parsing or
    kwarg-based override. To add a new configuration, register a builder.

    The pretrained checkpoint is downloaded on first use: timm models from the
    HuggingFace Hub (``timm/*``), Inception from the torch-fidelity release URL.

    The returned encoder is constructed on CPU; the caller is expected to
    call ``.to(device)`` on the result (matches the standard ``nn.Module``
    construction convention).

    Args:
        name: registered encoder name (see ``_REGISTRY`` keys).

    Returns:
        A frozen ``FeatureEncoder`` on CPU.

    Raises:
        ValueError: if ``name`` is not in the registry.
    """
    if name not in _REGISTRY:
        raise ValueError(f"unknown feature encoder {name!r}; registered: {sorted(_REGISTRY)}")
    return _REGISTRY[name]()


# -----------------------------------------------------------------------------
# timm ViT-style encoder
# -----------------------------------------------------------------------------


class _TimmViTEncoder(FeatureEncoder):
    """Wraps a timm ViT for single- or multi-layer feature extraction.

    Single-layer (``layers=None``): ``model.forward_features(x)`` → pool →
    ``[(B, D)]``.
    Multi-layer (``layers=[...]``): via ``forward_intermediates`` (modern
    timm, preferred), falling back to ``get_intermediate_layers``
    (DINOv2-style) and finally forward hooks on ``model.blocks[i]`` with
    manual ``model.norm()`` applied.

    Forward always returns a ``List[Tensor]`` of length ``num_layers``, each
    of shape ``(B, feat_dim)``.

    Constructor expects the registered builder to pass a fully-resolved
    config (timm_name, target_size, pool, layers). Pool capability
    (e.g. CLS / attn_pool presence) is checked defensively, but valid
    combinations are the builder's responsibility.
    """

    def __init__(
        self,
        timm_name: str,
        canonical_name: str,
        target_size: int,
        pool: str,
        layers: T.Optional[T.List[int]],
        num_classes: int = 0,
    ):
        """Build a frozen timm-ViT-based feature extractor.

        The pretrained weights come from the HuggingFace Hub via
        ``_create_timm_model_from_hf``. The model is frozen and in eval mode; the
        encoder is left on CPU, and the caller is expected to ``.to(device)``
        after construction.

        ``num_classes=0`` (the default, and every FEATURE encoder) drops the
        classifier head, so ``forward_features`` + pool is the whole model and
        ``feat_dim`` is the trunk width. A nonzero value KEEPS the checkpoint's
        head and makes ``feat_dim`` its output width -- only useful to a
        subclass that forwards through it, which is what CLIP's visual
        projection needs; see ``_TimmCLIPProjEncoder``.

        Validates that the requested ``pool`` is compatible with the loaded
        model:
          - ``pool="cls"`` requires ``model.num_prefix_tokens > 0``.
          - ``pool="attn_pool"`` requires ``model.attn_pool`` to exist.
          - ``pool="mean"`` always works (mean over patch tokens).

        Pulls per-model ``mean`` / ``std`` from
        ``timm.data.resolve_data_config(model.pretrained_cfg)`` and stores
        them as buffers, so SigLIP gets ``(0.5, 0.5, 0.5)`` automatically
        and CLIP gets its own values without the caller hardcoding.

        Args:
            timm_name:
                Full timm model identifier (e.g.
                ``"vit_large_patch14_dinov2.lvd142m"``).
            canonical_name:
                The family-only short name used as ``self.family_name`` and
                as the prefix of ``self.name``. For multi-layer encoders the
                final ``self.name`` is ``f"{canonical_name}_<i1>_<i2>_..."``.
            target_size:
                Resolution to resize inputs to before forwarding (square).
            pool:
                ``"cls"``, ``"mean"``, or ``"attn_pool"``. The registered
                builder picks a value compatible with this specific model.
            layers:
                If ``None``, single-layer extraction (``forward_features``).
                If ``[i1, i2, ...]``, multi-layer extraction at those block
                indices.

        Raises:
            ValueError: if ``pool`` is incompatible with the model
                (no CLS token / no attn_pool head) or unrecognized.
        """
        super().__init__()
        from timm.data import resolve_data_config  # noqa: PLC0415

        # ---- Load timm model (frozen, no-classifier head) ----
        self.model = _create_timm_model_from_hf(timm_name, is_vit=True, num_classes=num_classes)
        self.model.eval().requires_grad_(False)

        # ---- Pool capability checks (defensive — registered builders should
        #      pass valid combos, but catch builder typos early) ----
        self.num_prefix_tokens = int(getattr(self.model, "num_prefix_tokens", 0))
        self.has_attn_pool = hasattr(self.model, "attn_pool") and self.model.attn_pool is not None
        if pool == "cls" and self.num_prefix_tokens == 0:
            raise ValueError(f"{canonical_name} has no CLS token but pool='cls' was requested")
        if pool == "attn_pool" and not self.has_attn_pool:
            raise ValueError(f"{canonical_name} has no attn_pool head but pool='attn_pool' was requested")
        if pool not in ("cls", "mean", "attn_pool"):
            raise ValueError(f"unknown pool {pool!r} (valid: 'cls', 'mean', 'attn_pool')")

        # ---- Preprocessing buffers (per-model mean/std from timm config) ----
        data_cfg = resolve_data_config(self.model.pretrained_cfg)
        mean = torch.tensor(data_cfg["mean"], dtype=torch.float32).view(1, 3, 1, 1)  # (1, 3, 1, 1)
        std = torch.tensor(data_cfg["std"], dtype=torch.float32).view(1, 3, 1, 1)  # (1, 3, 1, 1)
        self.register_buffer("_mean", mean)
        self.register_buffer("_std", std)

        # ---- Set encoder attributes ----
        self.target_size = int(target_size)
        self.pool = pool
        self.layers = list(layers) if layers is not None else None
        # feat_dim is the per-layer dim D regardless of single- or multi-layer. With a kept
        # head (num_classes > 0) the OUTPUT width is the head's, not the trunk's -- for CLIP
        # ViT-L/14 that is 768 projected vs 1024 pre-projection, and confusing the two is the
        # difference between the calibrated contrastive space and an uncalibrated one.
        self.feat_dim = int(num_classes) if num_classes > 0 else int(self.model.num_features)
        # family_name always tracks the family-only short name (no layer suffix).
        self.family_name = canonical_name

        if self.layers is None:
            self.num_layers = 1
            self.name = canonical_name
        else:
            self.num_layers = len(self.layers)
            self.name = f"{canonical_name}_" + "_".join(str(i) for i in self.layers)

    # ---- Public forward ----

    def forward(
        self,
        images: torch.Tensor,  # (b, 3, h, w) [0, 1]
    ) -> T.List[torch.Tensor]:
        """Extract pooled per-layer features.

        Pipeline:
          1. ``_preprocess`` — resize to ``(target_size, target_size)`` +
             per-model normalize.
          2. Run ``forward_features`` (single-layer) or ``_extract_multi``
             (multi-layer dispatch ladder).
          3. Pool tokens to ``(b, feat_dim)`` per layer.

        Args:
            images:
                (b, 3, h, w), pixels in ``[0, 1]``. Any ``h`` / ``w`` accepted.

        Returns:
            ``List[Tensor]`` of length ``self.num_layers``, each
            ``(b, self.feat_dim)``. Single-layer encoders return a list of
            length 1.
        """
        x = self._preprocess(images)  # (b, 3, target_size, target_size)
        if self.layers is None:
            feats = self.model.forward_features(x)  # (b, n, c)
            return [self._pool_tokens(feats)]  # [(b, d)]
        return self._extract_multi(x)  # k * (b, d)

    # ---- Preprocessing ----

    def _preprocess(
        self,
        x: torch.Tensor,  # (b, 3, h, w)
    ) -> torch.Tensor:
        """Resize input to ``(target_size, target_size)`` and apply per-model
        ImageNet-style normalization.

        Resize uses bicubic + ``antialias=True`` (matches FD-Loss exactly).
        Normalization uses the model-specific mean/std loaded from
        ``timm.data.resolve_data_config`` at construction time (so SigLIP /
        CLIP get their own values, not ImageNet's).

        Args:
            x:
                (b, 3, h, w), pixels in ``[0, 1]``.

        Returns:
            (b, 3, target_size, target_size), normalized.
        """
        h, w = x.shape[-2:]
        if h != self.target_size or w != self.target_size:
            x = F.interpolate(
                x,
                size=(self.target_size, self.target_size),
                mode="bicubic",
                align_corners=False,
                antialias=True,
            )
        return (x - self._mean) / self._std  # (b, 3, target_size, target_size)

    # ---- Pooling ----

    def _pool_tokens(
        self,
        feats: torch.Tensor,  # (b, n, c)
    ) -> torch.Tensor:
        """Pool a ViT block's token output ``(b, n, c)`` to ``(b, c)``.

        Pool semantics depend on ``self.pool``:
          - ``"cls"``: take the first prefix token, ``feats[:, 0]``.
          - ``"mean"``: mean over patch tokens (excluding prefix).
          - ``"attn_pool"``: call the model's dedicated attention-pool head.

        Args:
            feats:
                (b, n, c), ViT token output. ``n = num_prefix_tokens + num_patches``.

        Returns:
            (b, c), pooled features.

        Raises:
            RuntimeError: if ``self.pool`` is an unhandled value (should
                not happen — checked in ``__init__``).
        """
        if self.pool == "cls":
            return feats[:, 0]  # (b, c)
        if self.pool == "mean":
            return feats[:, self.num_prefix_tokens :].mean(dim=1)  # (b, c)
        if self.pool == "attn_pool":
            # Use the model's dedicated attention-pool head.
            attn_pool = getattr(self.model, "attn_pool", None)
            assert attn_pool is not None, "attn_pool requested but model.attn_pool is None"
            return attn_pool(feats)  # (b, c)
        raise RuntimeError(f"unhandled pool {self.pool!r}")

    # ---- Multi-layer extraction (dispatch ladder) ----

    def _extract_multi(
        self,
        x: torch.Tensor,  # (b, 3, target_size, target_size)
    ) -> T.List[torch.Tensor]:
        """Run multi-layer feature extraction at the indices in ``self.layers``.

        Tries three strategies in order, falling back on failure:

        1. ``model.forward_intermediates`` — modern timm API. Preferred:
           single forward pass, supports ``norm=True`` and explicit indices.
           If the model doesn't have it, or raises ``TypeError`` /
           ``NotImplementedError`` (older signature, unsupported model),
           we fall through.

        2. ``model.get_intermediate_layers`` — DINOv2-style API; timm
           preserves it for ViT models. Returns either ``(cls, patches)``
           tuples or just patch tensors depending on
           ``return_class_token``.

        3. Forward hooks on ``model.blocks[i]`` — universal fallback.
           Captures pre-final-norm output, applies ``model.norm`` manually
           before pooling. See ``_extract_multi_via_hooks``.

        All three paths apply final-norm + pool to produce ``(b, d)`` per
        requested layer.

        Args:
            x:
                (b, 3, target_size, target_size), preprocessed input.

        Returns:
            ``List[Tensor]`` of length ``len(self.layers)``, each
            ``(b, self.feat_dim)``.
        """
        # 1. forward_intermediates (modern timm, preferred path).
        if hasattr(self.model, "forward_intermediates"):
            try:
                feats_list = self.model.forward_intermediates(
                    x,
                    indices=self.layers,
                    output_fmt="NLC",
                    intermediates_only=True,
                    norm=True,
                )
                # feats_list: list of (b, n, c)
                return [self._pool_tokens(f) for f in feats_list]  # k * (b, d)
            except (TypeError, NotImplementedError):
                # Some older timm signatures / unsupported models — fall through.
                pass

        # 2. get_intermediate_layers (DINOv2 / classic timm ViT).
        if hasattr(self.model, "get_intermediate_layers"):
            return_class_token = self.pool == "cls"
            feats_list = self.model.get_intermediate_layers(
                x,
                n=self.layers,
                return_class_token=return_class_token,
                norm=True,
            )
            # feats_list is either:
            #   - list of (cls, patches) tuples when return_class_token=True
            #   - list of patch tensors otherwise
            pooled = []
            for item in feats_list:
                if return_class_token:
                    cls, _patches = item  # cls: (b, c); patches: (b, n_patch, c)
                    pooled.append(cls)
                else:
                    patches = item  # (b, n_patch, c)
                    pooled.append(patches.mean(dim=1))
            return pooled  # k * (b, d)

        # 3. Forward hooks fallback.
        return self._extract_multi_via_hooks(x)

    def _extract_multi_via_hooks(
        self,
        x: torch.Tensor,  # (b, 3, target_size, target_size)
    ) -> T.List[torch.Tensor]:
        """Universal multi-layer fallback via forward hooks on ``model.blocks``.

        Used when neither ``forward_intermediates`` nor
        ``get_intermediate_layers`` is available. Registers a forward hook
        on each requested block, runs ``model.forward_features``, captures
        each block's raw output (pre-final-norm), then applies the model's
        final ``norm`` manually and pools each layer.

        Hook handles are removed in a ``finally`` block so they don't
        accumulate across calls if the forward raises.

        Args:
            x:
                (b, 3, target_size, target_size), preprocessed input.

        Returns:
            ``List[Tensor]`` of length ``len(self.layers)``, each
            ``(b, self.feat_dim)``.
        """
        captured: T.Dict[int, torch.Tensor] = {}

        def make_hook(idx: int):
            def hook(_module, _inp, output):
                # ViT block output is (b, n, c).
                captured[idx] = output

            return hook

        handles = []
        for idx in self.layers:
            h = self.model.blocks[idx].register_forward_hook(make_hook(idx))
            handles.append(h)
        try:
            _ = self.model.forward_features(x)
        finally:
            for h in handles:
                h.remove()

        norm = getattr(self.model, "norm", None)
        pooled = []
        for idx in self.layers:
            f = captured[idx]
            if norm is not None:
                f = norm(f)
            pooled.append(self._pool_tokens(f))
        return pooled  # k * (b, d)


# -----------------------------------------------------------------------------
# timm CNN encoder (single-layer only)
# -----------------------------------------------------------------------------


class _TimmCNNEncoder(FeatureEncoder):
    """Wraps a timm CNN (e.g. ConvNeXt) for single-layer spatial-pooled features.

    Forward returns a list of length 1 for API consistency with the multi-layer
    case.
    """

    def __init__(
        self,
        timm_name: str,
        canonical_name: str,
        target_size: int,
    ):
        """Build a frozen timm-CNN feature extractor (single-layer only).

        Weights come from the HuggingFace Hub, as for ``_TimmViTEncoder``.

        Sets the model to eval mode and freezes all parameters. Per-model
        ``mean`` / ``std`` come from ``resolve_data_config``. Encoder is left
        on CPU; caller is expected to ``.to(device)``.

        ``self.pool`` is fixed to ``"spatial_mean"`` — CNN feature maps are
        spatially-pooled in ``forward``; there is no token-style pool option
        for CNNs in v1.

        Args:
            timm_name:
                Full timm model identifier (e.g.
                ``"convnextv2_base.fcmae_ft_in22k_in1k"``).
            canonical_name:
                Family-only short name; used as both ``self.name`` and
                ``self.family_name`` (CNN encoders are always single-layer).
            target_size:
                Resolution to resize inputs to before forwarding (square).
        """
        super().__init__()
        from timm.data import resolve_data_config  # noqa: PLC0415

        self.model = _create_timm_model_from_hf(timm_name, is_vit=False)
        self.model.eval().requires_grad_(False)

        data_cfg = resolve_data_config(self.model.pretrained_cfg)
        mean = torch.tensor(data_cfg["mean"], dtype=torch.float32).view(1, 3, 1, 1)
        std = torch.tensor(data_cfg["std"], dtype=torch.float32).view(1, 3, 1, 1)
        self.register_buffer("_mean", mean)
        self.register_buffer("_std", std)

        self.target_size = int(target_size)
        self.pool = "spatial_mean"
        self.layers = None
        self.feat_dim = int(self.model.num_features)
        self.num_layers = 1
        self.name = canonical_name
        self.family_name = canonical_name

    def forward(
        self,
        images: torch.Tensor,  # (b, 3, h, w) [0, 1]
    ) -> T.List[torch.Tensor]:
        """Extract last-stage spatial-pooled features.

        Pipeline: preprocess (resize + normalize) → ``forward_features`` →
        global-average-pool over the spatial dims to get ``(b, c)``.

        Args:
            images:
                (b, 3, h, w), pixels in ``[0, 1]``.

        Returns:
            ``[(b, self.feat_dim)]`` — list of length 1 (CNN encoders are
            always single-layer).
        """
        x = self._preprocess(images)  # (b, 3, target_size, target_size)
        feats = self.model.forward_features(x)  # (b, c, h', w')
        return [feats.mean(dim=[2, 3])]  # [(b, c)]

    def _preprocess(
        self,
        x: torch.Tensor,  # (b, 3, h, w)
    ) -> torch.Tensor:
        """Resize input to ``(target_size, target_size)`` and normalize.

        Same logic as ``_TimmViTEncoder._preprocess`` (bicubic + antialias
        + per-model mean/std).

        Args:
            x:
                (b, 3, h, w), pixels in ``[0, 1]``.

        Returns:
            (b, 3, target_size, target_size), normalized.
        """
        h, w = x.shape[-2:]
        if h != self.target_size or w != self.target_size:
            x = F.interpolate(
                x,
                size=(self.target_size, self.target_size),
                mode="bicubic",
                align_corners=False,
                antialias=True,
            )
        return (x - self._mean) / self._std  # (b, 3, target_size, target_size)


# -----------------------------------------------------------------------------
# InceptionV3 encoder (single-layer only)
# -----------------------------------------------------------------------------


class _InceptionEncoder(FeatureEncoder):
    """Wraps the OpenAI guided-diffusion / torch-fidelity InceptionV3.

    Forward returns the 2048-d pre-classifier pool feature (the "Inception
    activation" used by FID / FD-Loss) wrapped in a list of length 1 for API
    consistency with the multi-layer case. Inputs are ``(B, 3, H, W)`` floats
    in ``[0, 1]``; the wrapper handles the TF-compatible bilinear resize to
    299 and the [-1, 1] normalization internally.
    """

    def __init__(
        self,
        canonical_name: str,
    ):
        """Build the InceptionV3 feature extractor (single-layer only).

        The weights are downloaded from the torch-fidelity release URL by
        ``load_inception()``; the result is a frozen InceptionV3 in eval mode.

        Note that ``self.target_size = 299`` and the resize / normalize is
        performed inside the wrapped ``InceptionV3`` (TF-compatible bilinear
        + ``[-1, 1]`` rescale). The encoder's ``forward`` therefore does
        *not* call any ``_preprocess`` helper — the input goes straight to
        ``self.model``.

        Args:
            canonical_name:
                Short name; used as both ``self.name`` and
                ``self.family_name``.
        """
        super().__init__()
        # load_inception handles the download, weight-loading, eval(),
        # and freezing. Default device is "cpu"; caller is expected to
        # .to(device) later.
        self.model = load_inception(normalize=False)

        self.target_size = 299
        self.pool = "pool"
        self.layers = None
        self.feat_dim = 2048
        self.num_layers = 1
        self.name = canonical_name
        self.family_name = canonical_name

    def forward(
        self,
        images: torch.Tensor,  # (b, 3, h, w) [0, 1]
    ) -> T.List[torch.Tensor]:
        """Extract the 2048-d Inception pool feature.

        The wrapped ``InceptionV3`` does its own TF-compatible bilinear
        resize to 299×299 and ``[-1, 1]`` normalization, so we skip the
        usual ``_preprocess`` step. ``InceptionV3.forward`` returns
        ``(pool, logits_unbiased)``; we discard the logits.

        Args:
            images:
                (b, 3, h, w), pixels in ``[0, 1]``. Any ``h``/``w`` accepted.

        Returns:
            ``[(b, 2048)]`` — list of length 1 (Inception is single-layer).
        """
        # The InceptionV3 wrapper does its own resize + normalization.
        pool, _logits = self.model(images)  # (b, 2048), (b, 1008)
        return [pool]  # [(b, 2048)]


# -----------------------------------------------------------------------------
# Registered builders — one per supported configuration
# -----------------------------------------------------------------------------
#
# To add a new configuration (single- or multi-layer), append a new
# @register_feature_encoder(...) block. Each builder hard-codes the encoder's
# full config; there is no implicit promotion or kwarg overrides.


@register_feature_encoder("inception")
def _build_inception() -> FeatureEncoder:
    """Build the OpenAI guided-diffusion / torch-fidelity InceptionV3 encoder.

    Single-layer; emits the canonical 2048-d FID pool feature. Target size
    299, TF-compatible bilinear resize is built into the wrapper.
    """
    return _InceptionEncoder(
        canonical_name="inception",
    )


@register_feature_encoder("convnext_v2_base")
def _build_convnext_v2_base() -> FeatureEncoder:
    """Build ConvNeXt-V2 base (timm ``convnextv2_base.fcmae_ft_in22k_in1k``).

    Single-layer; emits a 1024-d spatially-pooled feature at target_size 224.
    Multi-layer is not supported in v1 (CNN feature pyramid has varying
    per-stage dim, needs a different concat policy).
    """
    return _TimmCNNEncoder(
        timm_name="convnextv2_base.fcmae_ft_in22k_in1k",
        canonical_name="convnext_v2_base",
        target_size=224,
    )


@register_feature_encoder("dinov2_vitl14")
def _build_dinov2_vitl14() -> FeatureEncoder:
    """Build DINOv2 ViT-L/14 (timm ``vit_large_patch14_dinov2.lvd142m``).

    Single-layer; emits the 1024-d CLS feature at target_size 252 = 18·14.
    Note: FD-Loss paper uses 256 here; we use 252 (closest multiple of 14
    below 256) so that timm's ``dynamic_img_pad`` doesn't kick in. Reference
    stats published by the paper at t=256 are not bit-compatible with this
    setting — fine for on-the-fly reference, problematic if loading the
    paper's ``.npz``.
    """
    return _TimmViTEncoder(
        timm_name="vit_large_patch14_dinov2.lvd142m",
        canonical_name="dinov2_vitl14",
        target_size=252,
        pool="cls",
        layers=None,
    )


@register_feature_encoder("dinov2_vitl14_4_11_17_23")
def _build_dinov2_vitl14_4_11_17_23() -> FeatureEncoder:
    """Build DINOv2 ViT-L/14 with multi-layer extraction at blocks 4/11/17/23.

    24-block ViT-L; these indices give roughly quarter-depth coverage.
    Each layer's CLS token is pooled to 1024-d; ``num_layers = 4``. Uses
    target_size 252 = 18·14 (see ``_build_dinov2_vitl14`` for rationale).
    """
    return _TimmViTEncoder(
        timm_name="vit_large_patch14_dinov2.lvd142m",
        canonical_name="dinov2_vitl14",  # family name; the constructor appends "_4_11_17_23" for self.name
        target_size=252,
        pool="cls",
        layers=[4, 11, 17, 23],
    )


@register_feature_encoder("mae_vitl16")
def _build_mae_vitl16() -> FeatureEncoder:
    """Build MAE ViT-L/16 (timm ``vit_large_patch16_224.mae``).

    Single-layer; emits the 1024-d CLS feature at target_size 224.
    """
    return _TimmViTEncoder(
        timm_name="vit_large_patch16_224.mae",
        canonical_name="mae_vitl16",
        target_size=224,
        pool="cls",
        layers=None,
    )


@register_feature_encoder("mae_vitl16_5_11_17_23")
def _build_mae_vitl16_5_11_17_23() -> FeatureEncoder:
    """Build MAE ViT-L/16 with multi-layer extraction at blocks 5/11/17/23.

    24-block ViT-L; CLS-pooled per layer; ``num_layers = 4``.
    """
    return _TimmViTEncoder(
        timm_name="vit_large_patch16_224.mae",
        canonical_name="mae_vitl16",
        target_size=224,
        pool="cls",
        layers=[5, 11, 17, 23],
    )


@register_feature_encoder("siglip_so400m")
def _build_siglip_so400m() -> FeatureEncoder:
    """Build SigLIP SO400M (timm ``vit_so400m_patch16_siglip_256.v2_webli``).

    Single-layer; emits the 1152-d attention-pool (MAP head) output at
    target_size 224. SigLIP has no CLS token — the MAP head is its
    architectural pooler.
    """
    return _TimmViTEncoder(
        timm_name="vit_so400m_patch16_siglip_256.v2_webli",
        canonical_name="siglip_so400m",
        target_size=224,
        pool="attn_pool",  # SigLIP uses MAP head, not CLS
        layers=None,
    )


@register_feature_encoder("siglip_so400m_6_13_19_26")
def _build_siglip_so400m_6_13_19_26() -> FeatureEncoder:
    """Build SigLIP SO400M with multi-layer extraction at blocks 6/13/19/26.

    27-block SO400M ViT. Pool is ``mean`` rather than ``attn_pool`` because
    the MAP head is a final-layer architectural component and doesn't apply
    per intermediate layer; we pool patch tokens instead.
    """
    return _TimmViTEncoder(
        timm_name="vit_so400m_patch16_siglip_256.v2_webli",
        canonical_name="siglip_so400m",
        target_size=224,
        pool="mean",  # multi-layer: attn_pool isn't applicable per-layer; use mean
        layers=[6, 13, 19, 26],
    )


@register_feature_encoder("clip_vitl14")
def _build_clip_vitl14() -> FeatureEncoder:
    """Build CLIP ViT-L/14 (timm ``vit_large_patch14_clip_224.openai``).

    Single-layer; emits the 1024-d CLS feature at target_size 252 = 18·14.
    Note: FD-Loss paper uses 256 here; we use 252 (closest multiple of 14
    below 256) so that timm's ``dynamic_img_pad`` doesn't kick in. Reference
    stats published by the paper at t=256 are not bit-compatible with this
    setting — fine for on-the-fly reference, problematic if loading the
    paper's ``.npz``.
    """
    return _TimmViTEncoder(
        timm_name="vit_large_patch14_clip_224.openai",
        canonical_name="clip_vitl14",
        target_size=252,
        pool="cls",
        layers=None,
    )


class _TimmCLIPProjEncoder(_TimmViTEncoder):
    """CLIP ViT-L/14 emitting the PROJECTED joint-space embedding, not the trunk CLS.

    THE DIFFERENCE FROM ``_TimmViTEncoder``, and why it matters. The base class stops after
    pooling, giving the 1024-d pre-projection CLS. CLIP's contrastive objective operates on
    the image embedding AFTER a linear projection into the shared multimodal space (768-d for
    ViT-L/14), L2-normalized -- so:

      * the TRUNK is the right space for a Fréchet-distance judge, which is what
        ``clip_vitl14`` exists for: the FD / CLIP-FID line of work deliberately uses trunk
        features, and ``_TimmViTEncoder`` is structurally pre-projection.
      * the PROJECTED space is the only one where a cosine similarity is calibrated, and it is
        the space the published image-image metric (CLIP-I, as used by DreamBooth / Textual
        Inversion) reports. A cosine in the trunk is not comparable to any published number.

    So this subclass keeps the checkpoint's head (``num_classes=768``, which loads
    ``visual.proj`` into ``head.weight``) and forwards through it. Everything else is
    inherited -- crucially ``_preprocess``, so the bicubic + antialias resize and the OpenAI
    mean/std cannot drift from the rest of the registry.

    ``pool="cls"`` is passed and is HONEST rather than dead metadata: timm's ``forward_head``
    for this model takes ``x[:, 0]`` before the head, so the CLS pool is exactly what happens
    inside the forward this class calls.

    Args:
    """

    #: CLIP ViT-L/14's shared multimodal width. Hardcoded rather than read from the checkpoint
    #: because it is what selects the head at construction time, before anything is loaded.
    PROJ_DIM: int = 768

    def __init__(self):
        super().__init__(
            timm_name="vit_large_patch14_clip_224.openai",
            # Shares `clip_vitl14`'s checkpoint: same weights, different read of them.
            canonical_name="clip_vitl14",
            # 252 = 18*14, matching `_build_clip_vitl14`. An exact multiple of the patch size,
            # so timm's `dynamic_img_pad` is inert here; `dynamic_img_size` is what allows any
            # size other than the checkpoint's 224 at all, and the loaders pass it.
            target_size=252,
            pool="cls",
            layers=None,
            num_classes=self.PROJ_DIM,
        )
        self.name = "clip_vitl14_proj"
        # ASSERTED, not trusted. If timm ever stops mapping `visual.proj` onto `head.weight`,
        # the head initializes RANDOMLY and this silently becomes a projection into noise -- the
        # loss would still train, badly, with no symptom. OpenAI's `visual.proj` has no bias;
        # timm adds one and it loads as zero, which is equivalent.
        head = self.model.head
        assert isinstance(head, nn.Linear) and head.out_features == self.PROJ_DIM, (
            f"expected a Linear(_, {self.PROJ_DIM}) head carrying CLIP's visual projection, got "
            f"{type(head).__name__}. timm's num_classes handling for this checkpoint changed."
        )
        assert float(head.weight.detach().abs().sum()) > 0.0, (
            "clip_vitl14_proj: head.weight is all zeros, so the visual projection did not load "
            "and this encoder would emit a constant. Check the downloaded checkpoint."
        )
        if head.bias is not None:
            assert float(head.bias.detach().abs().max()) == 0.0, (
                "clip_vitl14_proj: head.bias is nonzero, but OpenAI's visual.proj has no bias -- "
                "so this is not the projection, it is a trained classifier."
            )

    def forward(
        self,
        images: torch.Tensor,  # (b, 3, h, w) [0, 1]
    ) -> T.List[torch.Tensor]:
        """Extract the projected joint-space embedding.

        Args:
            images: (b, 3, h, w), pixels in ``[0, 1]``. Any ``h`` / ``w`` accepted.

        Returns:
            ``[(b, 768)]`` -- a list of length 1, matching the single-layer contract.
        """
        # `self.model(...)`, not `forward_features` + pool: that IS the difference from the base
        # class. timm's forward_head does cls-pool -> fc_norm -> head, and the head is the
        # projection. NOT L2-normalized here -- the consumer does that, because the base
        # contract is "pooled features" and FD-style consumers must not be silently normalized.
        return [self.model(self._preprocess(images))]  # [(b, 768)]


@register_feature_encoder("clip_vitl14_proj")
def _build_clip_vitl14_proj() -> FeatureEncoder:
    """Build CLIP ViT-L/14 emitting the PROJECTED 768-d joint-space embedding at 252 px.

    For image-image SIMILARITY (``CLIPSimilarityLoss``), not for FD -- see
    ``_TimmCLIPProjEncoder`` for why the two want different spaces. ``clip_vitl14`` is
    deliberately left alone: ``FDLoss`` wants the trunk.
    """
    return _TimmCLIPProjEncoder()


@register_feature_encoder("clip_vitl14_5_11_17_23")
def _build_clip_vitl14_5_11_17_23() -> FeatureEncoder:
    """Build CLIP ViT-L/14 with multi-layer extraction at blocks 5/11/17/23.

    24-block ViT-L; CLS-pooled per layer; ``num_layers = 4``. Uses
    target_size 252 = 18·14 (see ``_build_clip_vitl14`` for rationale).
    """
    return _TimmViTEncoder(
        timm_name="vit_large_patch14_clip_224.openai",
        canonical_name="clip_vitl14",
        target_size=252,
        pool="cls",
        layers=[5, 11, 17, 23],
    )
