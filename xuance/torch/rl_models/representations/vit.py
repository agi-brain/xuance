from typing import Optional, Sequence, Tuple, Union

import numpy as np
import torch
import torch.nn.functional as F

from xuance.torch import Module, ModuleList, Tensor, nn
from xuance.torch.rl_models.modules.outputs import RepresentationOutput


_DEFAULT_PATCH_DIVISORS: Tuple[int, ...] = (12, 8, 16, 10, 7, 5, 4, 2, 1)


def pair(t: Union[int, Sequence[int]]) -> Tuple[int, int]:
    """Convert an integer or 2-element sequence into a ``(height, width)`` tuple."""
    if isinstance(t, (tuple, list)):
        if len(t) != 2:
            raise ValueError(f"Expected a 2-element sequence for patch size, got {t}.")
        return int(t[0]), int(t[1])
    val = int(t)
    return val, val


def _normalize_image_shape(input_shape: Sequence[int]) -> Tuple[int, int, int, bool]:
    """Normalize 2D ``(H, W)`` or 3D ``(H, W, C)`` observation shape."""
    if len(input_shape) == 2:
        height, width = int(input_shape[0]), int(input_shape[1])
        total_channels = 1
        squeeze_channel = True
    elif len(input_shape) == 3:
        height, width, total_channels = int(input_shape[0]), int(input_shape[1]), int(input_shape[2])
        squeeze_channel = False
    else:
        raise ValueError(f"Expected 2D (H, W) or 3D (H, W, C) input_shape for Basic_ViT, got {input_shape}.")

    if height <= 0 or width <= 0 or total_channels <= 0:
        raise ValueError(f"All dimensions of input_shape must be positive, got {input_shape}.")
    return height, width, total_channels, squeeze_channel


def _resolve_channels(total_channels: int, channels: Optional[int], obs_type: Optional[str]) -> int:
    """Resolve per-frame color channels from explicit setting or observation type."""
    if channels is not None:
        resolved = int(channels)
        if resolved <= 0:
            raise ValueError(f"channels must be positive, got {channels}.")
        if total_channels % resolved != 0:
            raise ValueError(
                f"Total input channels ({total_channels}) must be divisible by channels ({resolved})."
            )
        return resolved

    if obs_type in ("rgb", "rgb_image") and total_channels % 3 == 0:
        return 3
    return 1


def _resolve_image_patch_size(
    height: int,
    width: int,
    image_patch_size: Optional[Union[int, Sequence[int]]],
) -> Tuple[int, int]:
    """Resolve and validate spatial patch dimensions."""
    if image_patch_size is None:
        for candidate in _DEFAULT_PATCH_DIVISORS:
            if height % candidate == 0 and width % candidate == 0:
                return candidate, candidate
        return 1, 1

    patch_h, patch_w = pair(image_patch_size)
    if patch_h <= 0 or patch_w <= 0:
        raise ValueError(f"image_patch_size must be positive, got {image_patch_size}.")
    if height % patch_h != 0 or width % patch_w != 0:
        raise ValueError(
            f"Image dimensions ({height}, {width}) must be divisible by patch size ({patch_h}, {patch_w})."
        )
    return patch_h, patch_w


class PatchEmbedding3D(Module):
    """3D spatio-temporal patch tokenization and linear projection."""

    def __init__(
        self,
        channels: int,
        patch_height: int,
        patch_width: int,
        frame_patch_size: int,
        embedding_dim: int,
        device: Optional[Union[str, int, torch.device]] = None,
    ) -> None:
        super().__init__()
        self.patch_height = patch_height
        self.patch_width = patch_width
        self.frame_patch_size = frame_patch_size
        patch_dim = channels * patch_height * patch_width * frame_patch_size
        self.proj = nn.Sequential(
            nn.LayerNorm(patch_dim, device=device),
            nn.Linear(patch_dim, embedding_dim, device=device),
            nn.LayerNorm(embedding_dim, device=device),
        )

    def forward(self, video: Tensor) -> Tensor:
        # video: (B, C, F, H, W) -> tokens: (B, nf * nh * nw, patch_dim)
        b, c, f, h, w = video.shape
        nf = f // self.frame_patch_size
        nh = h // self.patch_height
        nw = w // self.patch_width
        x = video.reshape(b, c, nf, self.frame_patch_size, nh, self.patch_height, nw, self.patch_width)
        x = x.permute(0, 2, 4, 6, 5, 7, 3, 1)
        x = x.reshape(b, nf * nh * nw, -1)
        return self.proj(x)


class FeedForward(Module):
    """Pre-LN Transformer feed-forward network."""

    def __init__(
        self,
        dim: int,
        hidden_dim: int,
        dropout: float = 0.0,
        device: Optional[Union[str, int, torch.device]] = None,
    ) -> None:
        super().__init__()
        self.net = nn.Sequential(
            nn.LayerNorm(dim, device=device),
            nn.Linear(dim, hidden_dim, device=device),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, dim, device=device),
            nn.Dropout(dropout),
        )

    def forward(self, x: Tensor) -> Tensor:
        return self.net(x)


class Attention(Module):
    """Pre-LN multi-head self-attention backed by PyTorch scaled dot-product attention."""

    def __init__(
        self,
        dim: int,
        heads: int = 8,
        dim_head: int = 64,
        dropout: float = 0.0,
        device: Optional[Union[str, int, torch.device]] = None,
    ) -> None:
        super().__init__()
        inner_dim = dim_head * heads
        project_out = not (heads == 1 and dim_head == dim)

        self.heads = heads
        self.dim_head = dim_head
        self.dropout_p = dropout

        self.norm = nn.LayerNorm(dim, device=device)
        self.to_qkv = nn.Linear(dim, inner_dim * 3, bias=False, device=device)
        self.to_out = (
            nn.Sequential(
                nn.Linear(inner_dim, dim, device=device),
                nn.Dropout(dropout),
            )
            if project_out
            else nn.Identity()
        )

    def forward(self, x: Tensor) -> Tensor:
        b, n, _ = x.shape
        x = self.norm(x)
        qkv = self.to_qkv(x).view(b, n, 3, self.heads, self.dim_head).permute(2, 0, 3, 1, 4)
        q, k, v = qkv.unbind(0)

        out = F.scaled_dot_product_attention(
            q,
            k,
            v,
            dropout_p=self.dropout_p if self.training else 0.0,
            is_causal=False,
        )
        out = out.transpose(1, 2).reshape(b, n, self.heads * self.dim_head)
        return self.to_out(out)


class Transformer(Module):
    """Stack of Pre-LN Transformer encoder blocks."""

    def __init__(
        self,
        dim: int,
        depth: int,
        heads: int,
        dim_head: int,
        mlp_dim: int,
        dropout: float = 0.0,
        device: Optional[Union[str, int, torch.device]] = None,
    ) -> None:
        super().__init__()
        self.layers = ModuleList([])
        for _ in range(depth):
            self.layers.append(
                ModuleList(
                    [
                        Attention(dim, heads=heads, dim_head=dim_head, dropout=dropout, device=device),
                        FeedForward(dim, mlp_dim, dropout=dropout, device=device),
                    ]
                )
            )

    def forward(self, x: Tensor) -> Tensor:
        for attn, ff in self.layers:
            x = attn(x) + x
            x = ff(x) + x
        return x


class ViT(Module):
    """3D Vision Transformer backbone for spatio-temporal visual observations."""

    def __init__(
        self,
        *,
        input_shape: Sequence[int],
        image_patch_size: Union[int, Sequence[int]],
        frame_patch_size: int,
        final_dim: int,
        embedding_dim: int,
        depth: int,
        heads: int,
        FFN_dim: int,
        pool: str = "mean",
        channels: int = 1,
        dim_head: int = 64,
        dropout: float = 0.0,
        emb_dropout: float = 0.0,
        device: Optional[Union[str, int, torch.device]] = None,
    ) -> None:
        super().__init__()
        if pool not in ("cls", "mean"):
            raise ValueError(f"pool must be either 'cls' or 'mean', got {pool!r}.")

        image_height, image_width, total_channels, _ = _normalize_image_shape(input_shape)
        if channels <= 0 or total_channels % channels != 0:
            raise ValueError(
                f"Total input channels ({total_channels}) must be divisible by channels ({channels})."
            )
        frames = total_channels // channels

        patch_height, patch_width = _resolve_image_patch_size(image_height, image_width, image_patch_size)
        if frame_patch_size <= 0 or frames % frame_patch_size != 0:
            raise ValueError(
                f"Frames ({frames}) must be divisible by frame_patch_size ({frame_patch_size})."
            )

        self.channels = channels
        self.frames = frames
        self.pool = pool

        num_patches = (image_height // patch_height) * (image_width // patch_width) * (frames // frame_patch_size)
        self.to_patch_embedding = PatchEmbedding3D(
            channels=channels,
            patch_height=patch_height,
            patch_width=patch_width,
            frame_patch_size=frame_patch_size,
            embedding_dim=embedding_dim,
            device=device,
        )

        num_tokens = num_patches + 1 if pool == "cls" else num_patches
        self.pos_embedding = nn.Parameter(torch.empty(1, num_tokens, embedding_dim, device=device))
        nn.init.trunc_normal_(self.pos_embedding, std=0.02)

        if pool == "cls":
            self.cls_token = nn.Parameter(torch.empty(1, 1, embedding_dim, device=device))
            nn.init.trunc_normal_(self.cls_token, std=0.02)
        else:
            self.cls_token = None

        self.dropout = nn.Dropout(emb_dropout)
        self.transformer = Transformer(
            embedding_dim, depth, heads, dim_head, FFN_dim, dropout=dropout, device=device
        )
        self.to_latent = nn.Identity()
        self.mlp_head = nn.Sequential(
            nn.LayerNorm(embedding_dim, device=device),
            nn.Linear(embedding_dim, final_dim, device=device),
        )

    def forward(self, video: Tensor) -> Tensor:
        if video.ndim == 4:
            b, c_total, h, w = video.shape
            if self.channels == 1:
                video = video.unsqueeze(1)
            else:
                if c_total != self.frames * self.channels:
                    raise ValueError(
                        f"Expected {self.frames * self.channels} channels, got {c_total}."
                    )
                video = video.reshape(b, self.frames, self.channels, h, w).transpose(1, 2)
        elif video.ndim != 5:
            raise ValueError(f"Expected 4D (B, C*F, H, W) or 5D (B, C, F, H, W) input, got {video.ndim}D.")

        x = self.to_patch_embedding(video)
        b = x.shape[0]

        if self.cls_token is not None:
            cls_tokens = self.cls_token.expand(b, -1, -1)
            x = torch.cat((cls_tokens, x), dim=1)

        x = x + self.pos_embedding[:, : x.shape[1]]
        x = self.dropout(x)
        x = self.transformer(x)

        x = x.mean(dim=1) if self.pool == "mean" else x[:, 0]
        x = self.to_latent(x)
        return self.mlp_head(x)


class Basic_ViT(Module):
    """Process image observations with a 3D Vision Transformer representation encoder."""

    def __init__(
        self,
        input_shape: Sequence[int],
        image_patch_size: Optional[Union[int, Sequence[int]]] = None,
        frame_patch_size: Optional[int] = None,
        final_dim: Optional[int] = None,
        embedding_dim: Optional[int] = None,
        depth: Optional[int] = None,
        heads: Optional[int] = None,
        FFN_dim: Optional[int] = None,
        pool: Optional[str] = None,
        channels: Optional[int] = None,
        dim_head: Optional[int] = None,
        dropout: Optional[float] = None,
        emb_dropout: Optional[float] = None,
        device: Optional[Union[str, int, torch.device]] = "cpu",
        obs_type: Optional[str] = None,
        **kwargs,
    ) -> None:
        super(Basic_ViT, self).__init__()
        height, width, total_channels, squeeze_channel = _normalize_image_shape(input_shape)
        resolved_channels = _resolve_channels(total_channels, channels, obs_type)
        resolved_patch = _resolve_image_patch_size(height, width, image_patch_size)
        resolved_frame_patch = 1 if frame_patch_size is None else int(frame_patch_size)
        resolved_final_dim = 64 if final_dim is None else int(final_dim)
        resolved_embedding_dim = 64 if embedding_dim is None else int(embedding_dim)
        resolved_depth = 1 if depth is None else int(depth)
        resolved_heads = 2 if heads is None else int(heads)
        resolved_ffn_dim = resolved_embedding_dim if FFN_dim is None else int(FFN_dim)
        resolved_pool = "mean" if pool is None else pool
        resolved_dropout = 0.0 if dropout is None else float(dropout)
        resolved_emb_dropout = 0.0 if emb_dropout is None else float(emb_dropout)

        if dim_head is None:
            resolved_dim_head = (
                resolved_embedding_dim // resolved_heads
                if resolved_embedding_dim % resolved_heads == 0
                else 16
            )
        else:
            resolved_dim_head = int(dim_head)

        for name, value in (
            ("final_dim", resolved_final_dim),
            ("embedding_dim", resolved_embedding_dim),
            ("depth", resolved_depth),
            ("heads", resolved_heads),
            ("FFN_dim", resolved_ffn_dim),
            ("dim_head", resolved_dim_head),
        ):
            if value <= 0:
                raise ValueError(f"{name} must be positive, got {value}.")
        if not (0.0 <= resolved_dropout < 1.0) or not (0.0 <= resolved_emb_dropout < 1.0):
            raise ValueError("dropout and emb_dropout must be in [0, 1).")

        self._height = height
        self._width = width
        self._total_channels = total_channels
        self._squeeze_channel = squeeze_channel
        self.channels = resolved_channels
        self.frames = total_channels // resolved_channels
        self.output_shapes = {"state": (resolved_final_dim,)}
        self.device = device

        self.model = ViT(
            input_shape=(height, width, total_channels),
            image_patch_size=resolved_patch,
            frame_patch_size=resolved_frame_patch,
            final_dim=resolved_final_dim,
            embedding_dim=resolved_embedding_dim,
            depth=resolved_depth,
            heads=resolved_heads,
            FFN_dim=resolved_ffn_dim,
            pool=resolved_pool,
            channels=resolved_channels,
            dim_head=resolved_dim_head,
            dropout=resolved_dropout,
            emb_dropout=resolved_emb_dropout,
            device=device,
        )

    def _to_image_tensor(self, observations: Union[Tensor, np.ndarray, Sequence]) -> Tensor:
        target_device = self.model.pos_embedding.device
        target_dtype = self.model.pos_embedding.dtype
        if isinstance(observations, Tensor):
            tensor_obs = observations.to(device=target_device)
        else:
            tensor_obs = torch.as_tensor(np.asarray(observations), device=target_device)
        if not tensor_obs.is_floating_point() or tensor_obs.dtype == torch.float64:
            tensor_obs = tensor_obs.to(dtype=target_dtype)
        return tensor_obs / 255.0

    def forward(
        self,
        observations: Union[Tensor, np.ndarray, Sequence],
        **kwargs,
    ) -> RepresentationOutput:
        tensor_obs = self._to_image_tensor(observations)
        if self._squeeze_channel and tensor_obs.ndim >= 2 and tensor_obs.shape[-2:] == (self._height, self._width):
            tensor_obs = tensor_obs.unsqueeze(-1)

        if tensor_obs.ndim < 3 or tensor_obs.shape[-3:] != (self._height, self._width, self._total_channels):
            raise ValueError(
                f"Expected trailing observation shape {(self._height, self._width, self._total_channels)}, "
                f"got {tuple(tensor_obs.shape)}."
            )

        batch_shape = tensor_obs.shape[:-3]
        if len(batch_shape) == 0:
            flat_obs = tensor_obs.unsqueeze(0)
        elif len(batch_shape) == 1:
            flat_obs = tensor_obs
        else:
            flat_obs = tensor_obs.reshape(-1, self._height, self._width, self._total_channels)

        b = flat_obs.shape[0]
        video = flat_obs.reshape(b, self._height, self._width, self.frames, self.channels).permute(0, 4, 3, 1, 2)
        embeddings = self.model(video)

        if len(batch_shape) == 0:
            embeddings = embeddings.squeeze(0)
        elif len(batch_shape) > 1:
            embeddings = embeddings.reshape(*batch_shape, -1)

        return RepresentationOutput(embeddings=embeddings)


__all__ = [
    "PatchEmbedding3D",
    "FeedForward",
    "Attention",
    "Transformer",
    "ViT",
    "Basic_ViT",
]
