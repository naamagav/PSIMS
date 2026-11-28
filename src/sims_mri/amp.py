"""Mixed-precision helpers.

Only the decoder MLP is autocast. The coordinate path (PSF tap coordinates,
registration warp, hash encoder) stays fp32: tap offsets are ~bf16 resolution
in [-1, 1] coordinates and would be silently quantized. AMP is enabled only on
GPUs with tensor cores (sm_80+: bf16, sm_70/75: fp16 + GradScaler).
"""

import contextlib

import torch


def resolve_amp(enabled: bool, device: torch.device):
    """Return ``(enabled, dtype, reason)`` for autocast on this device."""
    if not enabled:
        return False, torch.float32, "AMP not requested"
    if device.type != "cuda" or not torch.cuda.is_available():
        return False, torch.float32, f"AMP needs CUDA (device is {device.type})"

    # Decided from the compute capability, not torch.cuda.is_bf16_supported(),
    # which also returns True for emulated (slow) bf16.
    major, minor = torch.cuda.get_device_capability(device)
    name = torch.cuda.get_device_name(device)
    if major >= 8:
        return True, torch.bfloat16, f"{name} (sm_{major}{minor}): bf16 tensor cores"
    if major == 7:
        return True, torch.float16, f"{name} (sm_{major}{minor}): fp16 tensor cores"
    return False, torch.float32, (
        f"AMP disabled: {name} (sm_{major}{minor}) has no tensor cores -- bf16 "
        "would be emulated via fp32 and fp16 runs at a reduced rate, so neither "
        "is faster than plain fp32"
    )


def autocast(enabled: bool, dtype: torch.dtype, device: torch.device):
    """Autocast context for the decoder only; a no-op when AMP is off."""
    if not enabled:
        return contextlib.nullcontext()
    return torch.autocast(device_type=device.type, dtype=dtype)


def make_grad_scaler(enabled: bool, dtype: torch.dtype):
    """GradScaler for fp16; disabled for bf16 (wide enough exponent) and fp32."""
    use = bool(enabled and dtype == torch.float16)
    try:
        return torch.amp.GradScaler("cuda", enabled=use)
    except (AttributeError, TypeError):  # older torch
        return torch.cuda.amp.GradScaler(enabled=use)


def step(optimizer, loss, scaler):
    """Backward + optimizer step, routed through the scaler when it is active."""
    if scaler is not None and scaler.is_enabled():
        scaler.scale(loss).backward()
        scaler.step(optimizer)
        scaler.update()
    else:
        loss.backward()
        optimizer.step()
