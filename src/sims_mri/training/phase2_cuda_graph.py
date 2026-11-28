"""Opt-in fixed-shape Phase 2 forward/backward replay, never optimizer capture."""

import copy
import time

import torch

from sims_mri.acceleration.siren_spec import extract_siren_spec


def prepare_graph_constants(registration, input_mapper, coordinates):
    """Hoist only original scalar tensors; no arithmetic substitutions."""
    from sims_mri.hash_encoder_wrapper_freenerf import HashEncoderWrapper

    if not isinstance(input_mapper, HashEncoderWrapper):
        raise ValueError("Phase 2 CUDA graph requires the original HashEncoderWrapper")
    spec = extract_siren_spec(registration)
    if spec.source != "IDIR.networks.networks.Siren":
        raise ValueError("Phase 2 CUDA graph requires the original IDIR Siren")
    embedder = input_mapper.hash_embedder
    embedder.register_buffer(
        "_phase2_graph_hash_mask",
        torch.tensor((1 << embedder.log2_hashmap_size) - 1, device=coordinates.device),
        persistent=False,
    )
    values = {layer.omega for layer in spec.layers if layer.omega is not None}
    if spec.output_scale != 1.0:
        values.add(spec.output_scale)
    return {value: coordinates.new_tensor(value) for value in values}


class Phase2CudaGraph:
    """Capture deterministic Phase 2 losses at fixed shapes.

    The caller owns sampling and Adam; registration grads are rebound after each
    replay and output scalars are cloned.
    """

    def __init__(
        self,
        registration,
        input_mapper,
        image_model,
        image_loss,
        bending_loss,
        sample_inputs,
        alpha,
        warmup=2,
    ):
        started = time.perf_counter()
        self.registration = registration
        self.parameters = tuple(registration.parameters())
        self.modules = (registration, input_mapper, image_model)
        self.alpha = alpha
        self.replays = 0
        if not self.parameters or any(
            p.device.type != "cuda" or p.dtype != torch.float32 for p in self.parameters
        ):
            raise ValueError("Phase 2 CUDA graph requires FP32 NVIDIA CUDA parameters")
        if torch.version.hip is not None or not torch.is_grad_enabled():
            raise ValueError("Phase 2 CUDA graph requires NVIDIA CUDA and autograd enabled")
        device = self.parameters[0].device
        if any(
            t.device != device or t.dtype != torch.float32 or t.requires_grad for t in sample_inputs
        ):
            raise ValueError("Phase 2 CUDA graph requires constant FP32 inputs on the model device")
        if (
            input_mapper.training
            or image_model.training
            or any(p.requires_grad for m in (input_mapper, image_model) for p in m.parameters())
        ):
            raise ValueError("Phase 2 CUDA graph requires frozen eval image modules")
        if (type(image_model).__module__, type(image_model).__name__) != (
            "multi_contrast_inr.model",
            "MLPv1",
        ):
            raise ValueError("Phase 2 CUDA graph supports the original MLPv1 image model only")
        if any(
            p.device != device or p.dtype != torch.float32
            for m in self.modules
            for p in m.parameters()
        ):
            raise ValueError("Phase 2 CUDA graph requires same-device FP32 models")
        if any(
            isinstance(m, torch.nn.modules.dropout._DropoutNd) and m.training and m.p
            for root in self.modules
            for m in root.modules()
        ):
            raise ValueError("Phase 2 CUDA graph does not support stochastic dropout")
        self.inputs = tuple(t.detach().clone() for t in sample_inputs)
        self.image_loss, self.bending_loss = image_loss, bending_loss
        saved_grads = tuple(p.grad for p in self.parameters)
        before = [{k: v.detach().clone() for k, v in m.state_dict().items()} for m in self.modules]
        counters = copy.deepcopy(input_mapper.hash_embedder._backend_counts)
        cpu_rng = torch.get_rng_state()
        cuda_rng = torch.cuda.get_rng_state(device)
        torch.cuda.synchronize(device)
        stream = torch.cuda.Stream(device=device)
        stream.wait_stream(torch.cuda.current_stream(device))
        try:
            with torch.cuda.stream(stream):
                for _ in range(warmup):
                    registration.zero_grad(set_to_none=True)
                    self._forward_backward()
            torch.cuda.current_stream(device).wait_stream(stream)
            torch.cuda.synchronize(device)
            registration.zero_grad(set_to_none=True)
            self.graph = torch.cuda.CUDAGraph()
            with torch.cuda.graph(self.graph, stream=stream):
                self.agreement, self.bending, self.total = self._forward_backward()
            torch.cuda.synchronize(device)
            self.grads = tuple(p.grad for p in self.parameters)
            if any(g is None or g.is_sparse for g in self.grads):
                raise RuntimeError("Phase 2 CUDA graph did not capture dense parameter gradients")
            for module, saved in zip(self.modules, before):
                if any(
                    not torch.equal(module.state_dict()[key], value) for key, value in saved.items()
                ):
                    raise RuntimeError("Phase 2 CUDA graph setup changed model state")
            if not torch.equal(cpu_rng, torch.get_rng_state()) or not torch.equal(
                cuda_rng, torch.cuda.get_rng_state(device)
            ):
                raise RuntimeError("Phase 2 CUDA graph setup consumed RNG")
        except Exception as exc:
            # Restore the state so a failed setup leaves nothing half-mutated.
            for module, saved in zip(self.modules, before):
                module.load_state_dict(saved)
            torch.set_rng_state(cpu_rng)
            torch.cuda.set_rng_state(cuda_rng, device)
            raise RuntimeError(
                "Phase 2 CUDA graph setup failed; requested graph mode has no silent fallback"
            ) from exc
        finally:
            for parameter, grad in zip(self.parameters, saved_grads):
                parameter.grad = grad
            input_mapper.hash_embedder._backend_counts = counters
        self.setup_seconds = time.perf_counter() - started
        self.parameter_addresses = tuple(p.data_ptr() for p in self.parameters)
        self.shapes = [list(t.shape) for t in self.inputs]
        self.warmup_steps = warmup

    def _forward_backward(self):
        coordinates, labels, bending_coordinates = self.inputs
        agreement = self.image_loss(coordinates, labels)
        bending = self.bending_loss(bending_coordinates)
        total = agreement + self.alpha * bending
        total.backward()
        return agreement, bending, total

    def replay(self, coordinates, labels, bending_coordinates):
        if tuple(p.data_ptr() for p in self.registration.parameters()) != self.parameter_addresses:
            raise ValueError("Phase 2 CUDA graph registration parameter storage changed")
        for incoming, static in zip((coordinates, labels, bending_coordinates), self.inputs):
            if (
                incoming.shape != static.shape
                or incoming.dtype != static.dtype
                or incoming.device != static.device
                or incoming.requires_grad
            ):
                raise ValueError("Phase 2 CUDA graph input shape/dtype/device/AD changed")
            static.copy_(incoming)
        self.graph.replay()
        for parameter, grad in zip(self.parameters, self.grads):
            parameter.grad = grad
        self.replays += 1
        return (
            self.agreement.detach().clone(),
            self.bending.detach().clone(),
            self.total.detach().clone(),
        )

    def receipt(self):
        return dict(
            setup_seconds=self.setup_seconds,
            replays=self.replays,
            warmup_steps=self.warmup_steps,
            input_shapes=self.shapes,
            optimizer_captured=False,
            sampling_captured=False,
        )
