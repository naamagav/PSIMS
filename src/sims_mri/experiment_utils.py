"""Shared helpers for the Phase 1/2/3 entrypoints."""

from __future__ import annotations

import csv
import fcntl
import os
import pathlib
import random
import re
import string
import time
from datetime import datetime
from typing import Any

import nibabel as nib
import numpy as np
import SimpleITK as sitk
import torch
import nibabel.processing as nip

from sims_mri.loader import InferDataset, get_coordinate_grid



def repo_root() -> pathlib.Path:
    """Return the repository root when running from the packaged src layout."""
    return pathlib.Path(__file__).resolve().parents[2]


def default_config_path(config_name: str = "oasis_fast_rigid_psf.yaml") -> str:
    """Return the canonical config path under configs/."""
    return str(repo_root() / "configs" / config_name)


_ANNOUNCED_AUTO_SPACING = set()


def _resolve_desired_spacing(config, zms):
    """Output voxel size (mm) as a length-3 array.

    ``DATASET.DESIRED_SPACING`` is ``[x, y, z]`` (default ``[1, 1, 1]``), or
    ``"auto"``: the LR's finest (in-plane) spacing, applied isotropically, so the
    acquired in-plane samples land on the output grid uninterpolated.
    """
    ds_cfg = getattr(config.DATASET, "DESIRED_SPACING", [1.0, 1.0, 1.0])
    if isinstance(ds_cfg, str):
        if ds_cfg.strip().lower() != "auto":
            raise ValueError(
                f"DESIRED_SPACING must be a 3-element list or the string 'auto', "
                f"got {ds_cfg!r}."
            )
        ds = np.full(3, float(np.min(zms)), dtype=float)
        # Announce each distinct result once (this is called several times per run).
        key = (round(float(ds[0]), 6), tuple(np.round(zms, 6)))
        if key not in _ANNOUNCED_AUTO_SPACING:
            _ANNOUNCED_AUTO_SPACING.add(key)
            print(f"[*] DESIRED_SPACING 'auto' -> {ds[0]:.4f} mm isotropic "
                  f"(LR spacing {np.round(zms, 4)})")
        return ds

    ds = np.asarray(ds_cfg, dtype=float)
    if ds.shape != (3,) or not np.all(ds > 0):
        raise ValueError(f"DESIRED_SPACING must be 3 positive values, got {ds_cfg!r}.")
    return ds


def isotropic_output_geometry(lr_path: str, config):
    """``(shape, affine)`` of the isotropic output grid, derived from the LR alone.

    ``config.DATASET.OUTPUT_GRID_ANCHOR``:

    ``"legacy"``     ``nib.affines.rescale_affine`` (historical behavior).
    ``"center"``     keeps the LR field-of-view centre.
    ``"lr_sample"``  snaps the output lattice onto the LR sample positions, so
                     observed samples are never interpolated.
    """
    anchor = str(getattr(config.DATASET, "OUTPUT_GRID_ANCHOR", "legacy"))

    img = nib.load(str(lr_path))
    aff = np.asarray(img.affine, dtype=np.float64)
    shp = np.asarray(img.shape[:3], dtype=float)

    # Affine column norms, not header zooms (those are float32-rounded).
    zms = nib.affines.voxel_sizes(aff)
    ds = _resolve_desired_spacing(config, zms)
    f = zms / ds
    new_shp = np.rint(shp * f).astype(int)

    if anchor == "legacy":
        new_aff = nib.affines.rescale_affine(
            aff, tuple(int(s) for s in shp), tuple(ds), tuple(new_shp)
        )
        return tuple(int(s) for s in new_shp), np.asarray(new_aff, dtype=np.float64)

    if anchor not in ("center", "lr_sample"):
        raise ValueError(
            f"Unknown OUTPUT_GRID_ANCHOR {anchor!r}; "
            "expected one of 'lr_sample', 'center', 'legacy'."
        )

    new_rzs = (aff[:3, :3] / zms) * ds

    # Offset of the first output voxel from the first LR voxel (LR voxel units),
    # anchored on the float centre so rounding is split between both ends.
    d = ((new_shp - 1) - (shp - 1) * f) / 2.0

    if anchor == "lr_sample":
        # Snap onto the LR sample positions (from the rounded factor).
        fi = np.rint(f)
        d = np.where((np.abs(f - fi) < 1e-3) & (fi >= 1), np.floor(fi / 2.0), d)

    new_aff = np.eye(4, dtype=np.float64)
    new_aff[:3, :3] = new_rzs
    new_aff[:3, 3] = aff[:3, 3] - new_rzs @ d
    return tuple(int(s) for s in new_shp), new_aff


def lr_on_output_grid(lr_path: str, config, order: int = 1) -> np.ndarray:
    """LR intensities resampled onto ``isotropic_output_geometry(...)``'s grid.

    ``order=1``: cubic overshoot would dilate a ``> 0`` foreground mask.
    """
    new_shp, new_aff = isotropic_output_geometry(lr_path, config)
    lr_img = nib.load(str(lr_path))
    resampled = nip.resample_from_to(lr_img, (new_shp, new_aff), order=order, cval=0)
    return np.asarray(resampled.get_fdata())


def get_image_frame(dataset, config, batch_size: int = 5000, input_idx: int = 0):
    if input_idx == 0:
        from multi_contrast_inr.dataset_utils import norm_grid

        # The output grid comes from the LR input alone; no ground truth is read.
        new_shp, new_aff = isotropic_output_geometry(str(dataset.lr_contrast1), config)
        image_dict = get_coordinate_grid(new_shp, new_aff)
        mgrid = image_dict["coordinates"]
        mgrid_affine = image_dict["affine"]
        out_dim_xyz = image_dict["dim"]

        min_c, max_c = dataset.coordinates_minmax
        mgrid = norm_grid(mgrid, xmin=min_c, xmax=max_c)
    elif input_idx == 1:
        mgrid = dataset.get_coordinates1()
        mgrid_affine = dataset.get_affine1()
        out_dim_xyz = dataset.get_dim1()
    elif input_idx == 2:
        mgrid = dataset.get_coordinates2()
        mgrid_affine = dataset.get_affine2()
        out_dim_xyz = dataset.get_dim2()
    else:
        raise AssertionError("wrong index")

    infer_data = InferDataset(mgrid)
    infer_loader = torch.utils.data.DataLoader(
        infer_data,
        batch_size=batch_size,
        shuffle=False,
        num_workers=config.SETTINGS.NUM_WORKERS,
    )
    out_image = np.zeros((int(out_dim_xyz.prod()), 1))

    return (mgrid_affine, infer_loader, out_image, out_dim_xyz)


def generate_unique_id() -> str:
    """Generate unique experiment ID: timestamp_random_pid."""
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    random_str = "".join(random.choices(string.ascii_lowercase + string.digits, k=4))
    pid = os.getpid()
    return f"{timestamp}_{random_str}_{pid}"


def hash_ckpt_for(model_path: str) -> str:
    """Map an image-model checkpoint path to the matching hash checkpoint path."""
    return model_path.replace("_model", "_hash")


def snapshot_state_to_cpu(model: Any):
    """Clone a module or tensor-like state dict payload to CPU."""
    return {k: v.cpu().clone() for k, v in model.state_dict().items()}


def resolve_mlflow_tracking_uri(cli_uri: str | None = None) -> str:
    """Resolve MLflow tracking URI; defaults to a local file store in ./mlruns."""
    raw_uri = cli_uri if cli_uri is not None else os.environ.get("MLFLOW_TRACKING_URI")
    if raw_uri:
        raw_uri = str(raw_uri).strip()

    if not raw_uri:
        default_store = pathlib.Path("mlruns").resolve()
        return f"file:{default_store.as_posix()}"

    if raw_uri.startswith("file:") or "://" in raw_uri or raw_uri.startswith("databricks"):
        return raw_uri

    store_path = pathlib.Path(raw_uri).expanduser().resolve()
    return f"file:{store_path.as_posix()}"


def mlflow_log_metrics(mlflow_module, metrics, step=None) -> None:
    """Safely log numeric metrics to MLflow."""
    if mlflow_module is None:
        return

    clean_metrics = {}
    for key, value in metrics.items():
        if value is None:
            continue
        try:
            clean_metrics[str(key)] = float(value)
        except (TypeError, ValueError):
            continue

    if not clean_metrics:
        return

    mlflow_module.log_metrics(clean_metrics, step=step)


def safe_append_to_csv(csv_path: str, row_data, fieldnames) -> bool:
    """Safely append to CSV with file locking to handle concurrent writes."""
    max_retries = 10
    file_exists = os.path.exists(csv_path)

    for attempt in range(max_retries):
        try:
            with open(csv_path, "a", newline="") as handle:
                fcntl.flock(handle.fileno(), fcntl.LOCK_EX)
                try:
                    writer = csv.DictWriter(handle, fieldnames=fieldnames)
                    if not file_exists and handle.tell() == 0:
                        writer.writeheader()
                    writer.writerow(row_data)
                finally:
                    fcntl.flock(handle.fileno(), fcntl.LOCK_UN)
                return True
        except IOError as exc:
            if attempt < max_retries - 1:
                time.sleep(0.1 + random.random() * 0.1)
            else:
                print(f"Failed to write to CSV after {max_retries} attempts: {exc}")
                return False
    return False


def shorten_project_name(project_name: str) -> str:
    """Shorten project names to keep paths concise."""
    if not project_name:
        return "proj"
    short = project_name
    replacements = {
        "rotation": "rot",
        "sigma": "s",
    }
    for old, new in replacements.items():
        short = short.replace(old, new)
    return short.replace("__", "_").strip("_")


def extract_parent_id_from_path(checkpoint_path: str) -> str | None:
    """Extract the parent experiment ID from a runs/{id}/... checkpoint path."""
    match = re.search(r"runs[/\\]([^/\\]+)[/\\]", checkpoint_path)
    if match:
        return match.group(1)
    return None
