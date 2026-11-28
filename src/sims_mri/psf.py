"""Slice-select PSF forward model.

Training compares ``PSF(model(x))`` with the acquired LR intensity, so the INR
converges to the latent pre-PSF isotropic volume. The kernel is a fixed Gaussian
slice profile (FWHM = slice thickness).
"""

import math
from typing import Callable, Optional, Tuple

import nibabel as nib
import numpy as np
import torch
import torch.nn as nn

# FWHM = 2 * sqrt(2 * ln 2) * sigma  ~= 2.35482 * sigma
FWHM_TO_SIGMA = 2.0 * math.sqrt(2.0 * math.log(2.0))

# Below this max/min voxel-size ratio the slice axis is not well defined.
MIN_ANISOTROPY = 1.5


def slice_psf_sigma_mm(slice_thickness_mm: float, fwhm_factor: float = 1.0) -> float:
    """Gaussian sigma (mm) for a slice profile whose FWHM is the slice thickness
    times `fwhm_factor`."""
    if slice_thickness_mm <= 0:
        raise ValueError(f"slice_thickness_mm must be > 0, got {slice_thickness_mm}")
    if fwhm_factor <= 0:
        raise ValueError(f"fwhm_factor must be > 0, got {fwhm_factor}")
    return (slice_thickness_mm * fwhm_factor) / FWHM_TO_SIGMA


def gaussian_tap_weights(
    num_taps: int, tap_spacing_mm: float, sigma_mm: float
) -> Tuple[np.ndarray, np.ndarray]:
    """Symmetric Gaussian quadrature taps ``(offsets_mm [K], weights [K])``.

    Weights sum to 1, so the [-1, 1] intensity scaling commutes with the blur.
    """
    if num_taps < 1:
        raise ValueError(f"num_taps must be >= 1, got {num_taps}")
    if num_taps % 2 == 0:
        raise ValueError(f"num_taps must be odd so the kernel is centered, got {num_taps}")

    half = (num_taps - 1) / 2.0
    offsets_mm = (np.arange(num_taps, dtype=np.float64) - half) * float(tap_spacing_mm)
    weights = np.exp(-(offsets_mm**2) / (2.0 * float(sigma_mm) ** 2))
    weights /= weights.sum()
    return offsets_mm, weights


def default_num_taps(sigma_mm: float, tap_spacing_mm: float, coverage: float = 2.0,
                     max_taps: int = 31) -> int:
    """Odd tap count covering +/- `coverage` sigma at `tap_spacing_mm` steps."""
    half = int(math.ceil(coverage * float(sigma_mm) / float(tap_spacing_mm)))
    return int(min(2 * max(half, 1) + 1, max_taps))


def slice_axis_from_affine(
    affine: np.ndarray, min_anisotropy: float = MIN_ANISOTROPY
) -> Tuple[int, np.ndarray]:
    """Return ``(slice_axis, voxel_sizes_mm)`` for an anisotropic LR grid."""
    affine = np.asarray(affine, dtype=np.float64)
    zooms = np.asarray(nib.affines.voxel_sizes(affine), dtype=np.float64)
    axis = int(np.argmax(zooms))
    ratio = float(zooms.max() / zooms.min())
    if ratio < min_anisotropy:
        raise ValueError(
            f"Volume is near-isotropic (voxel sizes {zooms}, max/min ratio {ratio:.3f} < "
            f"{min_anisotropy}); the slice-select axis is ambiguous. Disable the PSF or "
            f"pass an explicit slice axis."
        )
    return axis, zooms


class SlicePSF(nn.Module):
    """Applies a fixed 1D slice profile along one world-space direction.

    Evaluated as a K-tap quadrature: each coordinate is expanded into K offset
    coordinates, all go through the network, and the results are averaged with
    the kernel weights. Offsets are added in the acquisition frame, before any
    registration warp.
    """

    def __init__(
        self,
        offsets_norm: np.ndarray,
        weights: np.ndarray,
        sigma_mm: float,
        tap_spacing_mm: float,
        slice_axis: int,
        slice_thickness_mm: float,
        debug_checks: bool = False,
    ):
        super().__init__()
        offsets = torch.as_tensor(np.asarray(offsets_norm), dtype=torch.float32)
        w = torch.as_tensor(np.asarray(weights), dtype=torch.float32)
        if offsets.ndim != 2 or offsets.shape[1] != 3:
            raise ValueError(f"offsets_norm must be [K, 3], got {tuple(offsets.shape)}")
        if w.ndim != 1 or w.shape[0] != offsets.shape[0]:
            raise ValueError(f"weights must be [K] matching offsets, got {tuple(w.shape)}")

        self.register_buffer("offsets", offsets)
        self.register_buffer("weights", w)
        self.sigma_mm = float(sigma_mm)
        self.tap_spacing_mm = float(tap_spacing_mm)
        self.slice_axis = int(slice_axis)
        self.slice_thickness_mm = float(slice_thickness_mm)
        self.debug_checks = bool(debug_checks)
        # Tap precision is verified on the first call (every call with debug_checks).
        self._verified = False

    @property
    def num_taps(self) -> int:
        return int(self.offsets.shape[0])

    def tap_weights(self) -> torch.Tensor:
        """``[K]`` kernel weights."""
        return self.weights

    def offsets_mm(self) -> torch.Tensor:
        """Tap offsets along the slice axis, in mm (``[K]``)."""
        half = (self.num_taps - 1) / 2.0
        idx = torch.arange(self.num_taps, dtype=torch.float32, device=self.weights.device)
        return (idx - half) * self.tap_spacing_mm

    def effective_fwhm_mm(self) -> float:
        """FWHM of the Gaussian with the same second moment as the taps."""
        with torch.no_grad():
            w = self.tap_weights().float()
            var = (w * self.offsets_mm() ** 2).sum()
        return float(FWHM_TO_SIGMA * torch.sqrt(var).item())

    def extra_repr(self) -> str:
        return (
            f"num_taps={self.num_taps}, sigma_mm={self.sigma_mm:.4f}, "
            f"tap_spacing_mm={self.tap_spacing_mm:.4f}, slice_axis={self.slice_axis}, "
            f"slice_thickness_mm={self.slice_thickness_mm:.4f}"
        )

    def summary(self) -> dict:
        return {
            "psf_num_taps": self.num_taps,
            "psf_sigma_mm": round(self.sigma_mm, 6),
            "psf_tap_spacing_mm": round(self.tap_spacing_mm, 6),
            "psf_slice_axis": self.slice_axis,
            "psf_slice_thickness_mm": round(self.slice_thickness_mm, 6),
            "psf_effective_fwhm_mm": round(self.effective_fwhm_mm(), 6),
        }

    def tap_coords(self, coords: torch.Tensor) -> torch.Tensor:
        """Expand ``[N, 3]`` coordinates into ``[N, K, 3]`` tap coordinates."""
        return coords.unsqueeze(1) + self.offsets.to(coords.dtype).unsqueeze(0)

    def check_tap_separation(self, coords: torch.Tensor) -> float:
        """Smallest gap between consecutive taps; 0 means the kernel collapsed
        (e.g. tap coordinates built in reduced precision)."""
        if coords.numel() == 0 or self.num_taps < 2:
            return float("inf")
        taps = self.tap_coords(coords)
        gaps = (taps[:, 1:, :] - taps[:, :-1, :]).abs().amax(dim=-1)
        return float(gaps.min().item())

    def _verify_taps(self, coords: torch.Tensor, taps: torch.Tensor) -> None:
        """Raise on reduced-precision coordinates or collapsed tap offsets."""
        if coords.dtype not in (torch.float32, torch.float64):
            raise RuntimeError(
                f"SlicePSF received {coords.dtype} coordinates; tap offsets are ~"
                f"{self.tap_spacing_mm:g} mm and are lost or quantized at reduced "
                "precision, silently narrowing the PSF toward a delta function and "
                "returning training to the blur it was meant to remove. Build tap "
                "coordinates in fp32: keep the coordinate path, the registration "
                "warp and the hash encoder outside autocast (see sims_mri.amp)."
            )
        if self.num_taps < 2:
            return
        gap = (taps[:, 1:, :] - taps[:, :-1, :]).abs().amax(dim=-1).min()
        if not bool(gap > 0):
            raise RuntimeError(
                "SlicePSF taps collapsed onto identical coordinates even in "
                f"{coords.dtype}: the offsets are too small to be represented at "
                "these coordinate magnitudes. Check coord_scale and the LR affine."
            )

    def expand(self, coords: torch.Tensor) -> torch.Tensor:
        """``coords [N, 3]`` -> flattened tap coordinates ``[N*K, 3]``."""
        n = coords.shape[0]
        taps = self.tap_coords(coords)  # [N, K, 3]

        # An empty batch cannot consume the check.
        if n > 0 and (self.debug_checks or not self._verified):
            self._verify_taps(coords, taps)
            self._verified = True
        return taps.reshape(n * self.num_taps, 3)

    def reduce(self, values: torch.Tensor, n: int) -> torch.Tensor:
        """Tap predictions ``[N*K, 1]`` -> blurred prediction ``[N, 1]``."""
        # Reduce in fp32: under AMP the taps come back in bf16/fp16.
        values = values.reshape(n, self.num_taps).float()
        return (values * self.tap_weights().unsqueeze(0)).sum(dim=1, keepdim=True)

    def forward(
        self, coords: torch.Tensor, query_fn: Callable[[torch.Tensor], torch.Tensor]
    ) -> torch.Tensor:
        """``coords [N, 3]`` -> blurred prediction ``[N, 1]``."""
        n = coords.shape[0]
        if n == 0:
            return coords.new_zeros((0, 1))
        return self.reduce(query_fn(self.expand(coords)), n)


def build_slice_psf(
    affine: np.ndarray,
    coord_scale: float,
    fwhm_factor: float = 1.0,
    num_taps: Optional[int] = None,
    slice_thickness_mm: Optional[float] = None,
    tap_spacing_mm: Optional[float] = None,
    min_anisotropy: float = MIN_ANISOTROPY,
    sigma_coverage: float = 2.0,
    debug_checks: bool = False,
) -> SlicePSF:
    """Build a :class:`SlicePSF` from an LR volume's affine.

    Parameters
    ----------
    affine
        4x4 affine of the acquired LR volume; the slice direction is its column
        of largest voxel size (so oblique/rotated grids are handled).
    coord_scale
        Normalized-coordinate units per mm (see :func:`coord_scale_from_minmax`).
    slice_thickness_mm
        Defaults to the affine's slice spacing; set it when slices have a gap.
    tap_spacing_mm
        Quadrature step; defaults to the in-plane spacing.
    num_taps
        Defaults to ``2*ceil(sigma_coverage*sigma/spacing)+1``.
    """
    axis, zooms = slice_axis_from_affine(affine, min_anisotropy=min_anisotropy)
    affine = np.asarray(affine, dtype=np.float64)

    if slice_thickness_mm is None:
        slice_thickness_mm = float(zooms[axis])
    if tap_spacing_mm is None:
        tap_spacing_mm = float(zooms.min())
    if tap_spacing_mm <= 0:
        raise ValueError(f"tap_spacing_mm must be > 0, got {tap_spacing_mm}")
    if coord_scale <= 0:
        raise ValueError(f"coord_scale must be > 0, got {coord_scale}")

    sigma_mm = slice_psf_sigma_mm(slice_thickness_mm, fwhm_factor)

    if num_taps is None:
        num_taps = default_num_taps(sigma_mm, tap_spacing_mm, coverage=sigma_coverage)

    offsets_mm, weights = gaussian_tap_weights(num_taps, tap_spacing_mm, sigma_mm)

    direction = affine[:3, axis]
    norm = float(np.linalg.norm(direction))
    if norm <= 0:
        raise ValueError(f"Degenerate affine: column {axis} has zero length.")
    direction = direction / norm

    # mm offsets -> world displacement -> normalized-coordinate displacement
    offsets_norm = offsets_mm[:, None] * direction[None, :] * float(coord_scale)

    return SlicePSF(
        offsets_norm=offsets_norm,
        weights=weights,
        sigma_mm=sigma_mm,
        tap_spacing_mm=tap_spacing_mm,
        slice_axis=axis,
        slice_thickness_mm=slice_thickness_mm,
        debug_checks=debug_checks,
    )


def coord_scale_from_minmax(coordinates_minmax) -> float:
    """Normalized-coordinate units per mm (mirrors ``norm_grid`` to [-1, 1])."""
    min_c, max_c = float(coordinates_minmax[0]), float(coordinates_minmax[1])
    if not max_c > min_c:
        raise ValueError(f"Invalid coordinate range: {(min_c, max_c)}")
    return 2.0 / (max_c - min_c)


def build_slice_psf_from_config(psf_cfg, affine, coordinates_minmax, debug_checks=False):
    """Build a :class:`SlicePSF` from a config block, or None when disabled."""
    if psf_cfg is None or not bool(getattr(psf_cfg, "ENABLED", False)):
        return None
    return build_slice_psf(
        affine=affine,
        coord_scale=coord_scale_from_minmax(coordinates_minmax),
        fwhm_factor=float(getattr(psf_cfg, "FWHM_FACTOR", 1.0)),
        num_taps=getattr(psf_cfg, "NUM_TAPS", None),
        slice_thickness_mm=getattr(psf_cfg, "SLICE_THICKNESS_MM", None),
        tap_spacing_mm=getattr(psf_cfg, "TAP_SPACING_MM", None),
        debug_checks=debug_checks,
    )


def apply_psf(psf: Optional[SlicePSF], coords: torch.Tensor, query_fn) -> torch.Tensor:
    """``psf(coords, query_fn)`` when a PSF is configured, else ``query_fn(coords)``."""
    if psf is None:
        return query_fn(coords)
    return psf(coords, query_fn)
