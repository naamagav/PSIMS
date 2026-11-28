"""Instant-NGP style multi-resolution hash encoding for 3D coordinates.

Adapted from https://github.com/rebeccalyu666/ROVER_MRI (fda/models/hash_embeddings.py).
"""

from typing import Tuple

import torch
import torch.nn as nn


class _LockedLevel(torch.autograd.Function):
    """Zero-weight (locked) level that still returns a dense zero gradient,
    so AdamW decay, moments and step counts behave as without skipping."""

    @staticmethod
    def forward(ctx, weight, rows, counts):
        ctx.save_for_backward(weight)
        ctx.counts = counts
        counts["skipped_locked_forward_levels"] = counts.get("skipped_locked_forward_levels", 0) + 1
        return weight.new_zeros((rows, weight.shape[1]))

    @staticmethod
    def backward(ctx, grad_output):
        (weight,) = ctx.saved_tensors
        ctx.counts["skipped_locked_backward_levels"] = ctx.counts.get("skipped_locked_backward_levels", 0) + 1
        return torch.zeros_like(weight), None, None


class HashEmbedder(nn.Module):
    def __init__(
        self,
        n_input_dims: int = 3,
        otype: str = "HashGrid",
        n_levels: int = 16,
        n_features_per_level: int = 2,
        log2_hashmap_size: int = 19,
        base_resolution: int = 16,
        per_level_scale: float = 1.39,
        dtype: torch.dtype = torch.float32,
        image_training_backend: str = "torch",
        image_training_reduction: str = "atomic",
        image_inference_backend: str = "torch",
    ) -> None:
        super(HashEmbedder, self).__init__()
        assert n_input_dims == 3 and otype == "HashGrid"
        if image_training_backend not in ("torch", "triton"):
            raise ValueError("image_training_backend must be 'torch' or 'triton'")
        if image_inference_backend not in ("torch", "triton"):
            raise ValueError("image_inference_backend must be 'torch' or 'triton'")
        if image_training_reduction not in ("atomic", "torch_embedding"):
            raise ValueError("image_training_reduction must be 'atomic' or 'torch_embedding'")
        if image_training_backend != "triton" and image_training_reduction != "atomic":
            raise ValueError("image_training_reduction is configurable only for the Triton backend")

        self.n_levels = n_levels
        self.n_features_per_level = n_features_per_level
        self.log2_hashmap_size = log2_hashmap_size
        self.base_resolution = base_resolution
        self.b = per_level_scale
        # Plain attributes, so checkpoint keys are unchanged.
        self.image_training_backend = image_training_backend
        self.image_training_reduction = image_training_reduction
        self.image_inference_backend = image_inference_backend
        self._backend_counts = {}

        self.embeddings = nn.ModuleList(
            [
                nn.Embedding(2**self.log2_hashmap_size, self.n_features_per_level)
                for _ in range(n_levels)
            ]
        )
        for i in range(n_levels):
            nn.init.uniform_(self.embeddings[i].weight, a=-0.0001, b=0.0001)

        self.register_buffer(
            "box_offsets",
            torch.tensor([[[i, j, k] for i in [0, 1] for j in [0, 1] for k in [0, 1]]]),
        )

    def trilinear_interp(
        self,
        x: torch.Tensor,
        voxel_min_vertex: torch.Tensor,
        voxel_embedds: torch.Tensor,
    ) -> torch.Tensor:
        """
        x: B x 3
        voxel_min_vertex: B x 3
        voxel_embedds: B x 8 x 2
        """
        # source: https://en.wikipedia.org/wiki/Trilinear_interpolation
        weights = x - voxel_min_vertex

        # 0->000, 1->001, 2->010, 3->011, 4->100, 5->101, 6->110, 7->111
        c00 = (
            voxel_embedds[:, 0] * (1 - weights[:, 0][:, None])
            + voxel_embedds[:, 4] * weights[:, 0][:, None]
        )
        c01 = (
            voxel_embedds[:, 1] * (1 - weights[:, 0][:, None])
            + voxel_embedds[:, 5] * weights[:, 0][:, None]
        )
        c10 = (
            voxel_embedds[:, 2] * (1 - weights[:, 0][:, None])
            + voxel_embedds[:, 6] * weights[:, 0][:, None]
        )
        c11 = (
            voxel_embedds[:, 3] * (1 - weights[:, 0][:, None])
            + voxel_embedds[:, 7] * weights[:, 0][:, None]
        )

        c0 = c00 * (1 - weights[:, 1][:, None]) + c10 * weights[:, 1][:, None]
        c1 = c01 * (1 - weights[:, 1][:, None]) + c11 * weights[:, 1][:, None]

        c = c0 * (1 - weights[:, 2][:, None]) + c1 * weights[:, 2][:, None]

        return c

    def forward(self, x: torch.Tensor, active_levels=None) -> torch.Tensor:
        # Triton inference only when no gradient of any kind is requested.
        if (active_levels is None and self.image_inference_backend == "triton" and not torch.is_grad_enabled()
                and not x.requires_grad
                and torch.autograd.forward_ad.unpack_dual(x).tangent is None):
            from sims_mri.triton_hash_encoding import encode_inference
            result = encode_inference(self, x)
            self._record_backend("triton_inference_forward_calls")
            return result
        if active_levels is not None:
            if (not isinstance(active_levels, int) or isinstance(active_levels, bool)
                    or not 0 <= active_levels <= self.n_levels):
                raise ValueError("active_levels must be an integer in 0..n_levels")
            if self._torch_fallback_reason(x) is not None:
                raise RuntimeError("Locked-level skipping requires image training with constant coordinates")
        if self.image_training_backend == "triton":
            reason = self._torch_fallback_reason(x)
            if reason is None:
                from sims_mri.triton_hash_encoding import encode_training

                result = encode_training(self, x, active_levels=active_levels)
                self._record_backend("triton_forward_calls")
                return result
            self._record_backend(reason)

        x_embedded_all = []
        for i in range(self.n_levels):
            if active_levels is not None and i >= active_levels:
                x_embedded_all.append(_LockedLevel.apply(
                    self.embeddings[i].weight, x.shape[0], self._backend_counts))
                continue
            resolution = int(self.base_resolution * self.b**i)
            (
                voxel_min_vertex,
                hashed_voxel_indices,
                xi,
            ) = self.get_voxel_vertices(x, resolution)
            voxel_embedds = self.embeddings[i](hashed_voxel_indices)
            x_embedded = self.trilinear_interp(xi, voxel_min_vertex, voxel_embedds)
            x_embedded_all.append(x_embedded)
        return torch.cat(x_embedded_all, dim=-1)

    def _torch_fallback_reason(self, x: torch.Tensor):
        """Admit only first-order image training with constant coordinates."""
        if not self.training:
            return "torch_eval_calls"
        if not torch.is_grad_enabled():
            return "torch_no_grad_calls"
        if x.requires_grad:
            return "torch_coordinate_grad_calls"
        if torch.autograd.forward_ad.unpack_dual(x).tangent is not None:
            return "torch_forward_ad_calls"
        if not all(embedding.weight.requires_grad for embedding in self.embeddings):
            return "torch_frozen_embedding_calls"
        return None

    def _record_backend(self, name: str):
        self._backend_counts[name] = self._backend_counts.get(name, 0) + 1

    def image_training_audit(self) -> dict:
        return {
            "requested_backend": self.image_training_backend,
            "gradient_reduction": self.image_training_reduction,
            "n_levels": self.n_levels,
            "n_features_per_level": self.n_features_per_level,
            "log2_hashmap_size": self.log2_hashmap_size,
            "embedding_parameter_count": sum(p.numel() for p in self.parameters()),
            "embedding_dtypes": sorted({str(p.dtype) for p in self.parameters()}),
            "coordinate_grad_backend": "torch",
            "inference_backend": self.image_inference_backend,
            "counts": dict(self._backend_counts),
        }

    def get_voxel_vertices(
        self, xyz: torch.Tensor, resolution: float
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        xyz = xyz * resolution
        voxel_min_vertex = torch.floor(xyz).int()

        voxel_indices = voxel_min_vertex.unsqueeze(1) + self.box_offsets
        hashed_voxel_indices = _hash(voxel_indices, self.log2_hashmap_size,
                                     getattr(self, "_phase2_graph_hash_mask", None))

        return voxel_min_vertex, hashed_voxel_indices, xyz


def _hash(coords: torch.Tensor, log2_hashmap_size: int, device_mask=None) -> torch.Tensor:
    """
    coords: Coordinate tensor with up to 7 dimensions in the last axis.
    log2_hashmap_size: Base-2 logarithm of the hash table size.
    """
    primes = [1, 2654435761, 805459861, 3674653429, 2097192037, 1434869437, 2165219737]

    xor_result = torch.zeros_like(coords)[..., 0]
    for i in range(coords.shape[-1]):
        xor_result ^= coords[..., i] * primes[i]

    return (
        (torch.tensor((1 << log2_hashmap_size) - 1, device=xor_result.device)
         if device_mask is None else device_mask)
        & xor_result
    )
