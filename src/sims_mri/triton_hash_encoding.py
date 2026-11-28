"""FP32 Triton hash encoding for image training and inference.

Interpolation order and disabled FMA match the Torch path; coordinate and
higher-order derivatives stay in Torch.
"""

import torch

try:
    import triton
    import triton.language as tl
except ImportError as exc:
    raise RuntimeError(
        "TRAINING.IMAGE_HASH_BACKEND=triton requires the CUDA environment's Triton; "
        "no fallback is allowed for an eligible training call"
    ) from exc


@triton.jit
def _corner_hash(
    vx, vy, vz, OX: tl.constexpr, OY: tl.constexpr, OZ: tl.constexpr, HASH_MASK: tl.constexpr
):
    # uint32 multiplication gives the same low bits as Torch's int64 hash after
    # the mask. Corner order: 000, 001, 010, 011, 100, 101, 110, 111.
    hx = (vx + OX).to(tl.uint32)
    hy = (vy + OY).to(tl.uint32) * 2654435761
    hz = (vz + OZ).to(tl.uint32) * 805459861
    return ((hx ^ hy ^ hz) & HASH_MASK).to(tl.int64)


@triton.jit
def _position(X, point, n_points, resolution, XS0: tl.constexpr, XS1: tl.constexpr):
    offset = point.to(tl.int64) * XS0
    x = tl.load(X + offset, point < n_points, other=0) * resolution
    y = tl.load(X + offset + XS1, point < n_points, other=0) * resolution
    z = tl.load(X + offset + 2 * XS1, point < n_points, other=0) * resolution
    vx = tl.floor(x).to(tl.int32)
    vy = tl.floor(y).to(tl.int32)
    vz = tl.floor(z).to(tl.int32)
    return vx, vy, vz, x - vx.to(tl.float32), y - vy.to(tl.float32), z - vz.to(tl.float32)


@triton.jit
def _forward(
    X,
    W,
    OUT,
    n_points,
    resolution,
    XS0: tl.constexpr,
    XS1: tl.constexpr,
    FEATURES: tl.constexpr,
    HASH_MASK: tl.constexpr,
    BLOCK_P: tl.constexpr,
    BLOCK_F: tl.constexpr,
):
    point = tl.program_id(0) * BLOCK_P + tl.arange(0, BLOCK_P)
    feature = tl.arange(0, BLOCK_F)
    vx, vy, vz, wx, wy, wz = _position(X, point, n_points, resolution, XS0, XS1)
    mask = (point[:, None] < n_points) & (feature[None, :] < FEATURES)
    h000 = _corner_hash(vx, vy, vz, 0, 0, 0, HASH_MASK)
    h001 = _corner_hash(vx, vy, vz, 0, 0, 1, HASH_MASK)
    h010 = _corner_hash(vx, vy, vz, 0, 1, 0, HASH_MASK)
    h011 = _corner_hash(vx, vy, vz, 0, 1, 1, HASH_MASK)
    h100 = _corner_hash(vx, vy, vz, 1, 0, 0, HASH_MASK)
    h101 = _corner_hash(vx, vy, vz, 1, 0, 1, HASH_MASK)
    h110 = _corner_hash(vx, vy, vz, 1, 1, 0, HASH_MASK)
    h111 = _corner_hash(vx, vy, vz, 1, 1, 1, HASH_MASK)
    e000 = tl.load(W + h000[:, None] * FEATURES + feature[None, :], mask, other=0)
    e001 = tl.load(W + h001[:, None] * FEATURES + feature[None, :], mask, other=0)
    e010 = tl.load(W + h010[:, None] * FEATURES + feature[None, :], mask, other=0)
    e011 = tl.load(W + h011[:, None] * FEATURES + feature[None, :], mask, other=0)
    e100 = tl.load(W + h100[:, None] * FEATURES + feature[None, :], mask, other=0)
    e101 = tl.load(W + h101[:, None] * FEATURES + feature[None, :], mask, other=0)
    e110 = tl.load(W + h110[:, None] * FEATURES + feature[None, :], mask, other=0)
    e111 = tl.load(W + h111[:, None] * FEATURES + feature[None, :], mask, other=0)
    c00 = e000 * (1 - wx[:, None]) + e100 * wx[:, None]
    c01 = e001 * (1 - wx[:, None]) + e101 * wx[:, None]
    c10 = e010 * (1 - wx[:, None]) + e110 * wx[:, None]
    c11 = e011 * (1 - wx[:, None]) + e111 * wx[:, None]
    c0 = c00 * (1 - wy[:, None]) + c10 * wy[:, None]
    c1 = c01 * (1 - wy[:, None]) + c11 * wy[:, None]
    result = c0 * (1 - wz[:, None]) + c1 * wz[:, None]
    tl.store(OUT + point[:, None].to(tl.int64) * FEATURES + feature[None, :], result, mask)


@triton.jit
def _backward(
    X,
    G,
    DW,
    n_points,
    resolution,
    XS0: tl.constexpr,
    XS1: tl.constexpr,
    GS0: tl.constexpr,
    GS1: tl.constexpr,
    FEATURES: tl.constexpr,
    HASH_MASK: tl.constexpr,
    BLOCK_P: tl.constexpr,
    BLOCK_F: tl.constexpr,
):
    point = tl.program_id(0) * BLOCK_P + tl.arange(0, BLOCK_P)
    feature = tl.arange(0, BLOCK_F)
    vx, vy, vz, wx, wy, wz = _position(X, point, n_points, resolution, XS0, XS1)
    mask = (point[:, None] < n_points) & (feature[None, :] < FEATURES)
    grad = tl.load(
        G + point[:, None].to(tl.int64) * GS0 + feature[None, :].to(tl.int64) * GS1, mask, other=0
    )
    # Multiply in the reverse-mode order z, y, x (keeps Torch's rounding).
    for ox in tl.static_range(2):
        for oy in tl.static_range(2):
            for oz in tl.static_range(2):
                iz = wz if oz else 1 - wz
                iy = wy if oy else 1 - wy
                ix = wx if ox else 1 - wx
                value = ((grad * iz[:, None]) * iy[:, None]) * ix[:, None]
                index = _corner_hash(vx, vy, vz, ox, oy, oz, HASH_MASK)
                # Zero atomics are skipped; the gradient buffer is still dense.
                tl.atomic_add(
                    DW + index[:, None] * FEATURES + feature[None, :],
                    value,
                    mask=mask & (value != 0),
                    sem="relaxed",
                )


@triton.jit
def _vertex_backward(
    X,
    G,
    VERTEX_G,
    INDICES,
    n_points,
    resolution,
    XS0: tl.constexpr,
    XS1: tl.constexpr,
    GS0: tl.constexpr,
    GS1: tl.constexpr,
    FEATURES: tl.constexpr,
    HASH_MASK: tl.constexpr,
    BLOCK_P: tl.constexpr,
    BLOCK_F: tl.constexpr,
):
    """Emit Torch-compatible [point, corner, feature] inputs without reducing."""
    point = tl.program_id(0) * BLOCK_P + tl.arange(0, BLOCK_P)
    feature = tl.arange(0, BLOCK_F)
    vx, vy, vz, wx, wy, wz = _position(X, point, n_points, resolution, XS0, XS1)
    point_mask = point < n_points
    mask = point_mask[:, None] & (feature[None, :] < FEATURES)
    grad = tl.load(
        G + point[:, None].to(tl.int64) * GS0 + feature[None, :].to(tl.int64) * GS1, mask, other=0
    )
    for ox in tl.static_range(2):
        for oy in tl.static_range(2):
            for oz in tl.static_range(2):
                corner = ox * 4 + oy * 2 + oz
                iz = wz if oz else 1 - wz
                iy = wy if oy else 1 - wy
                ix = wx if ox else 1 - wx
                value = ((grad * iz[:, None]) * iy[:, None]) * ix[:, None]
                index = _corner_hash(vx, vy, vz, ox, oy, oz, HASH_MASK)
                tl.store(
                    VERTEX_G
                    + point[:, None].to(tl.int64) * (8 * FEATURES)
                    + corner * FEATURES
                    + feature[None, :],
                    value,
                    mask,
                )
                tl.store(INDICES + point.to(tl.int64) * 8 + corner, index, point_mask)


def _differentiable_embedding_grad(x, weight, grad, resolution, log2_size):
    """Torch-only backward when create_graph=True requests higher derivatives."""
    from sims_mri.hash_embeddings import _hash

    scaled = x * resolution
    minimum = torch.floor(scaled).int()
    fraction = scaled - minimum
    corners = torch.tensor(
        [[i, j, k] for i in (0, 1) for j in (0, 1) for k in (0, 1)],
        device=x.device,
    )
    index = _hash(minimum[:, None, :] + corners, log2_size)
    values = []
    for ox in (0, 1):
        for oy in (0, 1):
            for oz in (0, 1):
                iz = fraction[:, 2:3] if oz else 1 - fraction[:, 2:3]
                iy = fraction[:, 1:2] if oy else 1 - fraction[:, 1:2]
                ix = fraction[:, 0:1] if ox else 1 - fraction[:, 0:1]
                values.append(((grad * iz) * iy) * ix)
    values = torch.stack(values, dim=1).reshape(-1, weight.shape[1])
    return torch.zeros_like(weight).index_add(0, index.reshape(-1), values)


class _EncodeLevel(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x, weight, resolution, log2_size, counts, reduction):
        ctx.save_for_backward(x, weight)
        ctx.resolution = resolution
        ctx.log2_size = log2_size
        ctx.counts = counts
        ctx.reduction = reduction
        output = torch.empty((x.shape[0], weight.shape[1]), device=x.device, dtype=weight.dtype)
        if x.shape[0]:
            _forward[(triton.cdiv(x.shape[0], 16),)](
                x,
                weight,
                output,
                x.shape[0],
                resolution,
                x.stride(0),
                x.stride(1),
                weight.shape[1],
                (1 << log2_size) - 1,
                16,
                triton.next_power_of_2(weight.shape[1]),
                num_warps=4,
                enable_fp_fusion=False,
            )
        return output

    @staticmethod
    def backward(ctx, grad_output):
        x, weight = ctx.saved_tensors
        if torch.is_grad_enabled():
            grad_weight = _differentiable_embedding_grad(
                x,
                weight,
                grad_output,
                ctx.resolution,
                ctx.log2_size,
            )
            name = "torch_higher_order_backward_levels"
        else:
            if torch.are_deterministic_algorithms_enabled():
                raise RuntimeError(
                    "Experimental Triton image hash does not support deterministic algorithms"
                )
            if ctx.reduction == "atomic":
                # Dense gradient, like nn.Embedding (keeps AdamW decay/momentum).
                grad_weight = torch.zeros_like(weight)
                if x.shape[0]:
                    _backward[(triton.cdiv(x.shape[0], 16),)](
                        x,
                        grad_output,
                        grad_weight,
                        x.shape[0],
                        ctx.resolution,
                        x.stride(0),
                        x.stride(1),
                        grad_output.stride(0),
                        grad_output.stride(1),
                        weight.shape[1],
                        (1 << ctx.log2_size) - 1,
                        16,
                        triton.next_power_of_2(weight.shape[1]),
                        num_warps=4,
                        enable_fp_fusion=False,
                    )
                name = "triton_backward_levels"
            else:
                vertex_grad = torch.empty(
                    (x.shape[0], 8, weight.shape[1]),
                    device=x.device,
                    dtype=weight.dtype,
                )
                indices = torch.empty((x.shape[0], 8), device=x.device, dtype=torch.int64)
                if x.shape[0]:
                    _vertex_backward[(triton.cdiv(x.shape[0], 16),)](
                        x,
                        grad_output,
                        vertex_grad,
                        indices,
                        x.shape[0],
                        ctx.resolution,
                        x.stride(0),
                        x.stride(1),
                        grad_output.stride(0),
                        grad_output.stride(1),
                        weight.shape[1],
                        (1 << ctx.log2_size) - 1,
                        16,
                        triton.next_power_of_2(weight.shape[1]),
                        num_warps=4,
                        enable_fp_fusion=False,
                    )
                    ctx.counts["triton_vertex_gradient_levels"] = (
                        ctx.counts.get("triton_vertex_gradient_levels", 0) + 1
                    )
                    grad_weight = torch.ops.aten.embedding_dense_backward.default(
                        vertex_grad,
                        indices,
                        weight.shape[0],
                        -1,
                        False,
                    )
                else:
                    grad_weight = torch.zeros_like(weight)
                name = "torch_embedding_backward_levels"
        ctx.counts[name] = ctx.counts.get(name, 0) + 1
        return None, grad_weight, None, None, None, None


def encode_training(embedder, x, active_levels=None):
    """Strict admission; never silently cast, drop coordinate grads or disable AD."""
    if x.requires_grad or torch.autograd.forward_ad.unpack_dual(x).tangent is not None:
        raise RuntimeError("Triton image hash cannot accept coordinate derivatives; use Torch")
    if not torch.is_grad_enabled() or not embedder.training:
        raise RuntimeError("Triton image hash is admitted only for image training")
    if torch.are_deterministic_algorithms_enabled():
        raise RuntimeError(
            "Experimental Triton image hash does not support deterministic algorithms"
        )
    if not x.is_cuda or torch.version.hip is not None or x.dtype != torch.float32:
        raise RuntimeError("Triton image hash requires FP32 NVIDIA CUDA coordinates")
    if x.ndim != 2 or x.shape[1] != 3:
        raise RuntimeError("Triton image hash requires coordinates of shape [N, 3]")
    if not 1 <= embedder.log2_hashmap_size <= 30 or not 1 <= embedder.n_features_per_level <= 64:
        raise RuntimeError(
            "Triton image hash supports log2 sizes 1..30 and 1..64 features per level"
        )
    if embedder.image_training_reduction not in ("atomic", "torch_embedding"):
        raise RuntimeError("Unsupported Triton image hash gradient reduction")
    offsets_version = (id(embedder.box_offsets), embedder.box_offsets._version)
    if getattr(embedder, "_triton_offsets_version", None) != offsets_version:
        expected = [[[i, j, k] for i in (0, 1) for j in (0, 1) for k in (0, 1)]]
        if embedder.box_offsets.dtype != torch.int64 or embedder.box_offsets.tolist() != expected:
            raise RuntimeError(
                "Triton image hash requires the original box_offsets checkpoint values"
            )
        embedder._triton_offsets_version = offsets_version
    for table in embedder.embeddings:
        weight = table.weight
        if (
            weight.device != x.device
            or weight.dtype != torch.float32
            or not weight.is_contiguous()
            or not weight.requires_grad
            or tuple(weight.shape)
            != (1 << embedder.log2_hashmap_size, embedder.n_features_per_level)
            or table.sparse
            or table.scale_grad_by_freq
            or table.max_norm is not None
            or table.padding_idx is not None
        ):
            raise RuntimeError(
                "Triton image hash requires original contiguous FP32 dense Embedding Parameters"
            )
    resolutions = [int(embedder.base_resolution * embedder.b**i) for i in range(embedder.n_levels)]
    if any(resolution < 1 or resolution >= 2**30 for resolution in resolutions):
        raise RuntimeError(
            "Triton image hash resolution must be a positive int32 value below 2**30"
        )
    with torch.cuda.device(x.device):
        from sims_mri.hash_embeddings import _LockedLevel

        return torch.cat(
            [
                _EncodeLevel.apply(
                    x,
                    table.weight,
                    resolution,
                    embedder.log2_hashmap_size,
                    embedder._backend_counts,
                    embedder.image_training_reduction,
                )
                if active_levels is None or level < active_levels
                else _LockedLevel.apply(table.weight, x.shape[0], embedder._backend_counts)
                for level, (table, resolution) in enumerate(zip(embedder.embeddings, resolutions))
            ],
            dim=-1,
        )


def encode_inference(embedder, x):
    """Forward-only full-level encoding of normalized constant coordinates
    (same interpolation as training; frozen tables allowed, no level skipping)."""
    if torch.is_grad_enabled():
        raise RuntimeError("Triton inference requires no_grad or inference_mode")
    if x.requires_grad or torch.autograd.forward_ad.unpack_dual(x).tangent is not None:
        raise RuntimeError("Triton inference cannot accept coordinate derivatives; use Torch")
    if not x.is_cuda or torch.version.hip is not None or x.dtype != torch.float32:
        raise RuntimeError("Triton inference requires FP32 NVIDIA CUDA coordinates")
    if x.ndim != 2 or x.shape[1] != 3:
        raise RuntimeError("Triton inference requires coordinates of shape [N, 3]")
    if not 1 <= embedder.log2_hashmap_size <= 30 or not 1 <= embedder.n_features_per_level <= 64:
        raise RuntimeError(
            "Triton inference supports log2 sizes 1..30 and 1..64 features per level"
        )
    offsets_version = (id(embedder.box_offsets), embedder.box_offsets._version)
    if getattr(embedder, "_triton_offsets_version", None) != offsets_version:
        expected = [[[i, j, k] for i in (0, 1) for j in (0, 1) for k in (0, 1)]]
        if embedder.box_offsets.dtype != torch.int64 or embedder.box_offsets.tolist() != expected:
            raise RuntimeError(
                "Triton inference requires the original box_offsets checkpoint values"
            )
        embedder._triton_offsets_version = offsets_version
    for table in embedder.embeddings:
        weight = table.weight
        if (
            weight.device != x.device
            or weight.dtype != torch.float32
            or not weight.is_contiguous()
            or tuple(weight.shape)
            != (1 << embedder.log2_hashmap_size, embedder.n_features_per_level)
            or table.sparse
            or table.scale_grad_by_freq
            or table.max_norm is not None
            or table.padding_idx is not None
        ):
            raise RuntimeError(
                "Triton inference requires original contiguous FP32 dense Embedding Parameters"
            )
    resolutions = [int(embedder.base_resolution * embedder.b**i) for i in range(embedder.n_levels)]
    if any(resolution < 1 or resolution >= 2**30 for resolution in resolutions):
        raise RuntimeError("Triton inference resolution must be a positive int32 value below 2**30")
    outputs = []
    with torch.cuda.device(x.device):
        for table, resolution in zip(embedder.embeddings, resolutions):
            output = torch.empty(
                (x.shape[0], table.weight.shape[1]), device=x.device, dtype=torch.float32
            )
            if x.shape[0]:
                _forward[(triton.cdiv(x.shape[0], 16),)](
                    x,
                    table.weight,
                    output,
                    x.shape[0],
                    resolution,
                    x.stride(0),
                    x.stride(1),
                    table.weight.shape[1],
                    (1 << embedder.log2_hashmap_size) - 1,
                    16,
                    triton.next_power_of_2(table.weight.shape[1]),
                    num_warps=4,
                    enable_fp_fusion=False,
                )
            outputs.append(output)
        return torch.cat(outputs, dim=-1)
