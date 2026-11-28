"""Validate acceleration options and record each phase's runtime settings."""

import torch

from sims_mri.tensor_batches import inference_batch_size


def validate_phase2_optimization_options(config, *, run_phase1=False):
    """Reject opt-ins that the selected Phase 2 entrypoint cannot execute."""
    registration = config.REGISTRATION_MODEL
    graph = getattr(registration, "CUDA_GRAPH", False)
    if not isinstance(graph, bool):
        raise ValueError("REGISTRATION_MODEL.CUDA_GRAPH must be a boolean")
    if graph and (
        registration.TYPE != "siren"
        or getattr(registration, "STRATEGY", "full_grid") != "sampled_siren"
    ):
        raise ValueError(
            "REGISTRATION_MODEL.CUDA_GRAPH requires siren with STRATEGY=sampled_siren"
        )
    if run_phase1:
        defaults = {
            "IMAGE_HASH_BACKEND": "torch",
            "IMAGE_HASH_REDUCTION": "atomic",
            "IMAGE_SKIP_LOCKED_LEVELS": False,
            "IMAGE_AUTOCAST": "none",
            "IMAGE_FP32_FINAL_EPOCHS": 0,
            "IMAGE_FP32_OUTPUT_LAYER": False,
            "DEFER_BATCH_LOSS_SYNC": False,
        }
        requested = []
        for name, default in defaults.items():
            if name in ("IMAGE_AUTOCAST", "IMAGE_FP32_FINAL_EPOCHS", "IMAGE_FP32_OUTPUT_LAYER"):
                value = image_precision_option(config, name, default, phase=1)
                label = f"PHASE1_{name}" if hasattr(config.TRAINING, f"PHASE1_{name}") else name
            else:
                value, label = getattr(config.TRAINING, name, default), name
            if value != default:
                requested.append(label)
        if getattr(getattr(config, "INFERENCE", None), "IMAGE_HASH_BACKEND", "torch") != "torch":
            requested.append("INFERENCE.IMAGE_HASH_BACKEND")
        if requested:
            raise ValueError(
                "--run_phase1 does not support "
                + ", ".join(requested)
                + "; run phase1_generation first and provide --phase1_checkpoint"
            )


def configure_runtime(config, device):
    """Apply only explicitly requested matmul policy; retain historical defaults."""
    runtime = getattr(config, "RUNTIME", None)
    allow_tf32 = getattr(runtime, "ALLOW_TF32", None)
    if allow_tf32 is not None:
        if not isinstance(allow_tf32, bool):
            raise ValueError("RUNTIME.ALLOW_TF32 must be a boolean")
        torch.backends.cuda.matmul.allow_tf32 = allow_tf32
    fused = getattr(config.TRAINING, "FUSED_ADAMW", False)
    if not isinstance(fused, bool):
        raise ValueError("TRAINING.FUSED_ADAMW must be a boolean")
    if fused and torch.device(device).type != "cuda":
        raise ValueError("TRAINING.FUSED_ADAMW requires CUDA")
    compile_decoder = getattr(config.TRAINING, "COMPILE_DECODER", False)
    if not isinstance(compile_decoder, bool):
        raise ValueError("TRAINING.COMPILE_DECODER must be a boolean")
    best_state_on_device = getattr(config.TRAINING, "BEST_STATE_ON_DEVICE", False)
    if not isinstance(best_state_on_device, bool):
        raise ValueError("TRAINING.BEST_STATE_ON_DEVICE must be a boolean")
    generation = config.GENERATION_MODEL
    return {
        "device": str(device),
        "torch_version": str(torch.__version__),
        "cuda_version": torch.version.cuda,
        "allow_tf32_requested": allow_tf32,
        "allow_tf32_effective": torch.backends.cuda.matmul.allow_tf32,
        "float32_matmul_precision": torch.get_float32_matmul_precision(),
        "fused_adamw": fused,
        "compile_decoder": compile_decoder,
        "best_state_on_device": best_state_on_device,
        "device_batching": getattr(config.TRAINING, "DEVICE_BATCHING", False),
        "inference_batch_size": inference_batch_size(config),
        "inference_direct_batching": getattr(
            getattr(config, "INFERENCE", None), "DIRECT_BATCHING", False
        ),
        "generation_type": generation.TYPE,
        "generation_hidden_size": getattr(generation, "HIDDEN_SIZE", 1024)
        if generation.TYPE == "mlp"
        else None,
        "generation_num_layers": getattr(generation, "NUM_LAYERS", 4)
        if generation.TYPE == "mlp"
        else None,
    }


def build_image_optimizer(parameters, config, device, lr):
    """Retain AdamW defaults unless CUDA fused optimization is requested."""
    options = {}
    if getattr(config.TRAINING, "FUSED_ADAMW", False):
        if torch.device(device).type != "cuda":
            raise ValueError("TRAINING.FUSED_ADAMW requires CUDA")
        options["fused"] = True
    return torch.optim.AdamW(parameters, lr=lr, weight_decay=5e-5, **options)


def build_training_decoder(model, config):
    """torch.compile'd decoder for training (COMPILE_DECODER); shares `model`'s parameters."""
    if not getattr(config.TRAINING, "COMPILE_DECODER", False):
        return model
    return torch.compile(model, dynamic=True)


def image_precision_option(config, name, default, phase=None):
    """Resolve a phase override, falling back to the shared training option."""
    if phase is not None and (type(phase) is not int or phase not in (1, 3)):
        raise ValueError("Image precision phase must be 1 or 3")
    value = getattr(config.TRAINING, name, default)
    return getattr(config.TRAINING, f"PHASE{phase}_{name}", value) if phase is not None else value


def build_image_hash_backend(config, device):
    """Resolve the explicit Phase 1/3 hash backend before dataset processing."""
    backend = getattr(config.TRAINING, "IMAGE_HASH_BACKEND", "torch")
    reduction = getattr(config.TRAINING, "IMAGE_HASH_REDUCTION", "atomic")
    if backend not in ("torch", "triton"):
        raise ValueError("TRAINING.IMAGE_HASH_BACKEND must be 'torch' or 'triton'")
    if reduction not in ("atomic", "torch_embedding"):
        raise ValueError("TRAINING.IMAGE_HASH_REDUCTION must be 'atomic' or 'torch_embedding'")
    if backend == "torch":
        if reduction != "atomic":
            raise ValueError("TRAINING.IMAGE_HASH_REDUCTION requires IMAGE_HASH_BACKEND=triton")
        return backend, {"image_hash_backend": "torch"}
    if torch.device(device).type != "cuda" or torch.version.hip is not None:
        raise ValueError("TRAINING.IMAGE_HASH_BACKEND=triton requires NVIDIA CUDA")
    if torch.are_deterministic_algorithms_enabled():
        raise ValueError(
            "TRAINING.IMAGE_HASH_BACKEND=triton does not support deterministic algorithms"
        )
    # Import only when requested so ordinary PyTorch runs do not require Triton.
    from sims_mri.triton_hash_encoding import triton

    return backend, {
        "image_hash_backend": "triton",
        "image_hash_reduction": reduction,
        "image_hash_scope": "fp32_image_training_constant_coordinates",
        "image_hash_triton_version": triton.__version__,
        "image_hash_master_dtype": "float32",
        "image_hash_gradient_layout": "dense",
        "image_hash_gradient_reduction": (
            "nondeterministic_atomic_add"
            if reduction == "atomic"
            else "torch_embedding_dense_backward"
        ),
        "image_hash_coordinate_grad_backend": "torch",
        "image_hash_higher_order_backward_backend": "torch",
        "image_hash_inference_backend": getattr(
            getattr(config, "INFERENCE", None), "IMAGE_HASH_BACKEND", "torch"
        ),
    }


def completed_image_hash_audit(mapper):
    """Check that Triton processed every expected forward and backward level."""
    receipt = mapper.hash_embedder.image_training_audit()
    receipt["image_skip_locked_levels"] = mapper.image_skip_locked_levels
    if receipt["requested_backend"] == "triton":
        counts = receipt["counts"]
        forwards = counts.get("triton_forward_calls", 0)
        counter = (
            "triton_backward_levels"
            if receipt["gradient_reduction"] == "atomic"
            else "torch_embedding_backward_levels"
        )
        backwards = counts.get(counter, 0)
        skipped = counts.get("skipped_locked_backward_levels", 0)
        if (
            forwards == 0
            or backwards + skipped != forwards * receipt["n_levels"]
            or skipped != counts.get("skipped_locked_forward_levels", 0)
        ):
            raise RuntimeError(
                "Requested Triton image training did not complete matching forward/backward calls"
            )
        if (
            receipt["gradient_reduction"] == "torch_embedding"
            and counts.get("triton_vertex_gradient_levels", 0) != backwards
        ):
            raise RuntimeError(
                "Torch embedding reduction did not receive every Triton vertex-gradient level"
            )
        if (
            counts.get("torch_coordinate_grad_calls", 0)
            or counts.get("torch_higher_order_backward_levels", 0)
            or counts.get("torch_frozen_embedding_calls", 0)
        ):
            raise RuntimeError(
                "Image training unexpectedly required derivative fallback; inspect the hash audit"
            )
        if receipt["embedding_dtypes"] != ["torch.float32"]:
            raise RuntimeError("Triton image training changed embedding master dtypes")
    return receipt


def validate_exact_image_options(config):
    """Reject mixed precision in shared and phase-specific image options."""
    defaults = {
        "IMAGE_AUTOCAST": "none",
        "IMAGE_FP32_FINAL_EPOCHS": 0,
        "IMAGE_FP32_OUTPUT_LAYER": False,
        "DEFER_BATCH_LOSS_SYNC": False,
    }
    for name, default in defaults.items():
        for key in (name, f"PHASE1_{name}", f"PHASE3_{name}"):
            value = getattr(config.TRAINING, key, default)
            if type(value) is not type(default) or value != default:
                raise ValueError(
                    f"TRAINING.{key} is unsupported: exact-only image training requires {default!r}"
                )
