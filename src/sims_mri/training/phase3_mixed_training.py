"""Phase 3: mixed training on the fixed view plus registered moving view(s).

Two views by default; ``--phase2_checkpoint_view3`` adds a third. The third view
uses a second ``MultiViewDataset`` whose normalization is forced to the primary
one and then checked (``_check_dataset_alignment``).
"""

import argparse
import json
import os
import pathlib
import time
from datetime import datetime

import nibabel as nib
import numpy as np
import torch
import torch.nn as nn
import yaml
from sims_mri.utils import output_nifti, rescale_for_nifti

from IDIR.networks import networks
from sims_mri.experiment_utils import (
    default_config_path,
    extract_parent_id_from_path,
    generate_unique_id,
    get_image_frame,
    hash_ckpt_for,
    lr_on_output_grid,
    mlflow_log_metrics,
    resolve_mlflow_tracking_uri,
    safe_append_to_csv,
    shorten_project_name,
)
from sims_mri import amp as amp_utils
from sims_mri.training.inr_finetune import (
    INRFT_TAG,
    add_inr_finetune_args,
    finetune_params,
    held_progress,
    resolve_inr_finetune_args,
    run_inr_finetune,
    saved_epoch_from_ckpt,
)
from sims_mri.hash_encoder_wrapper_freenerf import HashEncoderWrapper
from sims_mri.loader import MultiViewDataset
from sims_mri.checkpoint_states import checkpoint_state, snapshot_best_state
from sims_mri.psf import build_slice_psf, coord_scale_from_minmax
from sims_mri.runtime_options import (
    build_image_hash_backend,
    build_image_optimizer,
    build_training_decoder,
    completed_image_hash_audit,
    configure_runtime,
    validate_exact_image_options,
)
from sims_mri.tensor_batches import build_training_batches, inference_batch_size
from sims_mri.utils import EarlyStopping
from multi_contrast_inr.model import MLPv1
from multi_contrast_inr.utils import dict2obj

try:
    import mlflow
except ImportError:  # pragma: no cover
    mlflow = None



# Per-view loss weights (3-view mode only): the two moving views share 1.0 so the
# fixed:moving balance matches 2-view training.
W_CONTRAST1 = 1.0  # fixed view (no registration)
W_CONTRAST2 = 0.5  # misaligned view (frozen Phase-2 model)
W_CONTRAST3 = 0.5  # second misaligned view (second frozen Phase-2 model)


def build_loss_tag(config):
    """Build a compact tag for the configured base loss."""
    base_loss = (
        str(getattr(config.TRAINING, "LOSS", "loss")).lower().replace("loss", "")
    )
    return base_loss


def _check_dataset_alignment(dataset, dataset_view3, tol=1e-4):
    """Fail if dataset_view3 does not share the primary normalization ranges."""
    intensity_mismatch = (
        abs(dataset.intensity_min - dataset_view3.intensity_min) > tol
        or abs(dataset.intensity_max - dataset_view3.intensity_max) > tol
    )
    coord_mismatch = (
        abs(dataset.coordinates_minmax[0] - dataset_view3.coordinates_minmax[0]) > tol
        or abs(dataset.coordinates_minmax[1] - dataset_view3.coordinates_minmax[1]) > tol
    )
    if intensity_mismatch or coord_mismatch:
        raise RuntimeError(
            "dataset (contrast1+contrast2) and dataset_view3 (contrast1+contrast3) "
            "still disagree despite the coordinates_minmax/intensity_minmax override:\n"
            f"  intensity: {dataset.intensity_min, dataset.intensity_max} vs "
            f"{dataset_view3.intensity_min, dataset_view3.intensity_max}\n"
            f"  coordinates: {dataset.coordinates_minmax} vs {dataset_view3.coordinates_minmax}\n"
            "Training on both under one shared model would silently mix "
            "incompatible normalized spaces. Refusing to proceed. If you "
            "expect these to match, check that the contrast1 file and dataset "
            "cache used for both instances are identical, and that no cache "
            "in preprocessed_data/ is stale."
        )
    print(
        "[*] Verified dataset/dataset_view3 share the same intensity and "
        "coordinate normalization ranges."
    )


def _build_registration_model(config, device):
    """Build an untrained registration model of the configured type."""
    if config.REGISTRATION_MODEL.TYPE == "mlp":
        return nn.Linear(512, 512).to(device)
    elif config.REGISTRATION_MODEL.TYPE == "siren":
        return networks.Siren([3, 256, 256, 256, 3], True, 32).to(device)
    raise ValueError(f"Unknown registration model type: {config.REGISTRATION_MODEL.TYPE}")


def _warps_coordinates(config):
    """True when the registration acts on coordinates (not on the encoding)."""
    return config.REGISTRATION_MODEL.TYPE != "mlp"


def _warp_coords(config, args, rotation_param, coords):
    """Apply a frozen coordinate-space registration to raw coordinates."""
    if config.REGISTRATION_MODEL.TYPE == "siren":
        displacement = rotation_param(coords)
        warped = torch.add(displacement, coords)
        if args.clamp_coords:
            warped = torch.clamp(warped, min=-1.0, max=1.0)
        return warped
    return torch.mm(coords, rotation_param)


def _apply_registration(config, args, input_mapper, rotation_param, coords):
    """Apply a frozen registration model + hash encoding to raw coordinates."""
    if not _warps_coordinates(config):
        return rotation_param(input_mapper(coords))
    return input_mapper(_warp_coords(config, args, rotation_param, coords))


# Rows per registration forward when precomputing warped taps (memory bound).
WARP_PRECOMPUTE_CHUNK = 262144


@torch.no_grad()
def _precompute_warped_taps(config, args, psf, rotation_param, coords, device):
    """Warp every training sample's PSF taps once through a frozen registration.

    Taps are offset in the acquisition frame before the warp. Returns
    ``[N, K*3]`` (``[N, 3]`` without a PSF), row-aligned with `coords`.
    """
    coords = coords.to(device)
    taps = psf.expand(coords) if psf is not None else coords
    warped = torch.empty_like(taps)
    for start in range(0, taps.shape[0], WARP_PRECOMPUTE_CHUNK):
        stop = start + WARP_PRECOMPUTE_CHUNK
        warped[start:stop] = _warp_coords(config, args, rotation_param, taps[start:stop])
    return warped.reshape(coords.shape[0], -1)


def _view_queries(config, args, psf, data, rotation_param_frozen, prewarped):
    """One view's query coordinates: PSF taps in the acquisition frame, then
    the frozen warp (already applied when `prewarped`)."""
    if rotation_param_frozen is not None and prewarped:
        return data.reshape(-1, 3)
    taps = psf.expand(data) if psf is not None else data
    if rotation_param_frozen is None:
        return taps
    return _warp_coords(config, args, rotation_param_frozen, taps)


def _fused_view_losses(views, input_mapper, decode, criterion):
    """Per-view losses from ONE hash-encoder and ONE decoder call.

    `views` holds ``(psf, queries, labels)``. A view with no foreground samples
    gets None.
    """
    losses = [None] * len(views)
    active = [i for i, (_, _, labels) in enumerate(views) if labels.numel() > 0]
    if not active:
        return losses
    queries = [views[i][1] for i in active]
    values = decode(input_mapper(torch.cat(queries)))
    for i, view_values in zip(active, values.split([q.shape[0] for q in queries])):
        psf, _, labels = views[i]
        target = psf.reduce(view_values, labels.shape[0]) if psf is not None else view_values
        losses[i] = criterion(target, labels)
    return losses


def parse_args():
    parser = argparse.ArgumentParser(
        description="Phase 3 Mixed Training Script with FreeNeRF-style Progressive Hash Unlock. "
                    "Takes Phase 1 and Phase 2 checkpoints and runs final mixed generation training. "
                    "Pass --phase2_checkpoint_view3 to train on three views instead of two."
    )

    # Config and basic args
    parser.add_argument(
        "--config",
        default=default_config_path(),
        help="config file (.yaml) containing the hyper-parameters for training.",
    )
    parser.add_argument("--logging", action="store_true")
    parser.add_argument(
        "--mlflow_tracking_uri",
        type=str,
        default=None,
        help="MLflow tracking URI (default: local file store at ./mlruns).",
    )
    parser.add_argument(
        "--mlflow_experiment",
        type=str,
        default=None,
        help="MLflow experiment name (default: project name).",
    )
    parser.add_argument(
        "--mlflow_run_name",
        type=str,
        default=None,
        help="MLflow run name (default: generated unique experiment ID).",
    )
    parser.add_argument("--batch_size", type=int, default=None)

    # Phase 1 checkpoint (image model)
    parser.add_argument(
        "--phase1_checkpoint",
        type=str,
        required=True,
        help="Path to Phase 1 image model checkpoint (*_model.pt).",
    )

    # Phase 2 checkpoint (registration model)
    parser.add_argument(
        "--phase2_checkpoint",
        type=str,
        required=True,
        help="Path to Phase 2 registration model checkpoint (*_rotation.pt).",
    )

    # Optional third view (enables 3-view mixed training)
    parser.add_argument(
        "--phase2_checkpoint_view3",
        type=str,
        default=None,
        help="Optional: Phase 2 registration model checkpoint for a third view "
             "(*_rotation.pt), e.g. the sagittal-misaligned view. Passing it enables "
             "3-view mixed training (one fixed + two registered views).",
    )
    parser.add_argument(
        "--lr_contrast3",
        type=str,
        default=None,
        help="Suffix identifying the contrast3 LR file (default: config.DATASET.LR_CONTRAST3). "
             "Only used together with --phase2_checkpoint_view3.",
    )

    # Phase 3 training parameters
    parser.add_argument(
        "--epochs",
        type=int,
        default=None,
        help="Number of Phase 3 mixed training epochs (overrides config generation_epochs).",
    )
    parser.add_argument(
        "--generation_epochs",
        type=int,
        default=None,
        help="Alias for --epochs.",
    )
    parser.add_argument(
        "--lr",
        type=float,
        default=None,
        help="Learning rate (default: from config).",
    )
    parser.add_argument(
        "--clamp_coords",
        action="store_true",
        help="Clamp displaced coordinates to [-1, 1] range.",
    )
    parser.add_argument(
        "--disable_early_stopping",
        action="store_true",
        help="Disable early stopping for Phase 3 mixed training.",
    )

    # Hash grid encoder arguments
    parser.add_argument(
        "--hash_n_levels",
        type=int,
        default=None,
        help="Number of resolution levels in hash grid (default: from config, fallback 16).",
    )
    parser.add_argument(
        "--hash_n_features_per_level",
        type=int,
        default=None,
        help="Number of features per level (default: from config, fallback 2).",
    )
    parser.add_argument(
        "--hash_log2_size",
        type=int,
        default=None,
        help="Log2 of hash table size (default: from config, fallback 19).",
    )
    parser.add_argument(
        "--hash_base_resolution",
        type=int,
        default=None,
        help="Base resolution at coarsest level (default: from config, fallback 16).",
    )
    parser.add_argument(
        "--hash_per_level_scale",
        type=float,
        default=None,
        help="Resolution multiplier between levels (default: from config, fallback 1.39).",
    )
    parser.add_argument(
        "--concat_coords",
        action="store_true",
        help="Concatenate original coordinates with hash embeddings (recommended).",
    )

    # Progressive hash unlock arguments (FreeNeRF-style)
    parser.add_argument(
        "--progressive_hash_unlock",
        action="store_true",
        help="Enable FreeNeRF-style progressive hash level unlock (coarse-to-fine)",
    )
    parser.add_argument(
        "--hash_unlock_end_fraction",
        type=float,
        default=None,
        help="Fraction of training at which all hash levels are unlocked (default: from config, fallback 0.9)",
    )

    # Dataset specific
    parser.add_argument("--subject_id", type=str, default=None)
    parser.add_argument(
        "--project",
        type=str,
        default=None,
        help="Override project / MLflow experiment name.",
    )
    parser.add_argument(
        "--output_dir",
        type=str,
        default=None,
        help="Output directory for Phase 3 results. If provided, creates subdirectory with unique_id. "
             "If not provided, creates runs/{unique_id}.",
    )

    # --- Slice-select PSF forward model / mixed precision ---
    parser.add_argument("--psf", dest="psf", action="store_true", default=None,
                        help="Model the slice-select PSF in the training forward pass.")
    parser.add_argument("--no-psf", dest="psf", action="store_false",
                        help="Disable the slice-select PSF forward model.")
    parser.add_argument("--psf-num-taps", type=int, default=None,
                        help="PSF quadrature taps (odd). Default: derived from sigma.")
    parser.add_argument("--psf-fwhm-factor", type=float, default=None,
                        help="Slice-profile FWHM relative to slice thickness (default 1.0).")
    parser.add_argument("--psf-slice-thickness-mm", type=float, default=None,
                        help="Override slice thickness (mm); default is the affine spacing.")
    parser.add_argument("--psf-debug-checks", action="store_true",
                        help="Verify PSF tap precision on every step (the first step "
                             "is always verified).")
    parser.add_argument("--amp", dest="amp", action="store_true", default=None,
                        help="Mixed precision for the decoder MLP (coordinates stay fp32).")
    parser.add_argument("--no-amp", dest="amp", action="store_false",
                        help="Disable mixed precision.")

    # --- INR fine-tune with the PSF fixed (see sims_mri.training.inr_finetune).
    # --inr-ft-init-checkpoint takes a finished phase 3 *_model_mix.pt.
    add_inr_finetune_args(parser)

    return parser.parse_args()


def main(args):
    print(args)
    overall_start_time = time.time()

    # Initialize
    os.environ["CUDA_DEVICE_ORDER"] = "PCI_BUS_ID"

    # Validate checkpoints exist
    if not os.path.exists(args.phase1_checkpoint):
        raise FileNotFoundError(f"Phase 1 checkpoint not found: {args.phase1_checkpoint}")
    if not os.path.exists(args.phase2_checkpoint):
        raise FileNotFoundError(f"Phase 2 checkpoint not found: {args.phase2_checkpoint}")

    # The view3 checkpoint (not the config) switches on 3-view mode.
    view3_enabled = args.phase2_checkpoint_view3 is not None
    if view3_enabled and not os.path.exists(args.phase2_checkpoint_view3):
        raise FileNotFoundError(
            f"Phase 2 view3 checkpoint not found: {args.phase2_checkpoint_view3}"
        )
    print(f"Mode: {'3-view' if view3_enabled else '2-view'} mixed training")

    # Load config
    with open(args.config) as f:
        config_dict = yaml.load(f, Loader=yaml.FullLoader)
    config = dict2obj(config_dict)

    # Apply config defaults for hash grid args (CLI overrides config)
    gen_cfg = config.GENERATION_MODEL
    if args.hash_n_levels is None:
        args.hash_n_levels = getattr(gen_cfg, "HASH_N_LEVELS", 16)
    if args.hash_n_features_per_level is None:
        args.hash_n_features_per_level = getattr(gen_cfg, "HASH_N_FEATURES_PER_LEVEL", 2)
    if args.hash_log2_size is None:
        args.hash_log2_size = getattr(gen_cfg, "HASH_LOG2_SIZE", 19)
    if args.hash_base_resolution is None:
        args.hash_base_resolution = getattr(gen_cfg, "HASH_BASE_RESOLUTION", 16)
    if args.hash_per_level_scale is None:
        args.hash_per_level_scale = getattr(gen_cfg, "HASH_PER_LEVEL_SCALE", 1.39)
    if args.hash_unlock_end_fraction is None:
        args.hash_unlock_end_fraction = getattr(gen_cfg, "HASH_UNLOCK_END_FRACTION", 0.9)
    if not args.concat_coords:
        args.concat_coords = getattr(gen_cfg, "CONCAT_COORDS", False)
    if not args.progressive_hash_unlock:
        args.progressive_hash_unlock = getattr(gen_cfg, "PROGRESSIVE_HASH_UNLOCK", False)

    # --- Slice-select PSF forward model (CLI overrides config) ---
    psf_cfg = getattr(config, "PSF", None)
    if args.psf is None:
        args.psf = bool(getattr(psf_cfg, "ENABLED", False)) if psf_cfg is not None else False
    if args.psf_num_taps is None and psf_cfg is not None:
        args.psf_num_taps = getattr(psf_cfg, "NUM_TAPS", None)
    if args.psf_fwhm_factor is None:
        args.psf_fwhm_factor = (
            float(getattr(psf_cfg, "FWHM_FACTOR", 1.0)) if psf_cfg is not None else 1.0
        )
    if args.psf_slice_thickness_mm is None and psf_cfg is not None:
        args.psf_slice_thickness_mm = getattr(psf_cfg, "SLICE_THICKNESS_MM", None)
    if args.amp is None:
        args.amp = bool(getattr(config.TRAINING, "AMP", False))
    resolve_inr_finetune_args(args, config)
    ft_tag = INRFT_TAG if args.inr_finetune else ""

    # Resolved only in 3-view mode.
    lr_contrast3 = None
    if view3_enabled:
        lr_contrast3 = args.lr_contrast3 or getattr(config.DATASET, "LR_CONTRAST3", None)
        if lr_contrast3 is None:
            raise ValueError(
                "contrast3 LR file not specified: pass --lr_contrast3 or set "
                "config.DATASET.LR_CONTRAST3 in the yaml."
            )

    def _build_psf(affine, coordinates_minmax, label):
        """Build the PSF for one view, or None when disabled."""
        if not args.psf:
            return None
        psf = build_slice_psf(
            affine=affine,
            coord_scale=coord_scale_from_minmax(coordinates_minmax),
            fwhm_factor=args.psf_fwhm_factor,
            num_taps=args.psf_num_taps,
            slice_thickness_mm=args.psf_slice_thickness_mm,
            debug_checks=args.psf_debug_checks,
        ).to(device)
        print(f"  PSF [{label}]: {psf}")
        return psf

    if args.disable_early_stopping:
        if hasattr(config.TRAINING, "EARLY_STOPPING"):
            config.TRAINING.EARLY_STOPPING.ENABLED = False
        config_dict.setdefault("TRAINING", {}).setdefault("EARLY_STOPPING", {})["ENABLED"] = False
        print("Early stopping disabled for Phase 3.")

    # Override config with CLI args
    if args.lr is not None:
        config.TRAINING.LR = args.lr
        config_dict["TRAINING"]["LR"] = args.lr

    if args.batch_size is not None:
        config.TRAINING.BATCH_SIZE = args.batch_size
        config_dict["TRAINING"]["BATCH_SIZE"] = args.batch_size

    # Handle epochs argument (--epochs takes priority over --generation_epochs)
    if args.epochs is not None:
        config.TRAINING.generation_epochs = args.epochs
        config_dict["TRAINING"]["generation_epochs"] = args.epochs
    elif args.generation_epochs is not None:
        config.TRAINING.generation_epochs = args.generation_epochs
        config_dict["TRAINING"]["generation_epochs"] = args.generation_epochs

    if args.subject_id is not None:
        config.DATASET.SUBJECT_ID = args.subject_id
        config_dict["DATASET"]["SUBJECT_ID"] = args.subject_id

    if args.project is not None:
        config.SETTINGS.PROJECT_NAME = args.project
        config_dict["SETTINGS"]["PROJECT_NAME"] = args.project

    # Set device
    if torch.cuda.is_available():
        device = torch.device("cuda")
    elif torch.backends.mps.is_available():
        device = torch.device("mps")
    else:
        device = torch.device("cpu")

    # Resolve the acceleration options before any data is loaded.
    validate_exact_image_options(config)
    runtime_receipt = configure_runtime(config, device)
    image_hash_backend, hash_receipt = build_image_hash_backend(config, device)
    runtime_receipt.update(hash_receipt)
    best_state_on_device = runtime_receipt["best_state_on_device"]
    print("SIMS_MRI_RUNTIME " + json.dumps(runtime_receipt, sort_keys=True))

    # Generate unique experiment ID
    unique_id = generate_unique_id()
    print(f"Experiment ID: {unique_id}")

    # Extract parent IDs from checkpoints
    parent_phase1_id = extract_parent_id_from_path(args.phase1_checkpoint)
    parent_phase2_id = extract_parent_id_from_path(args.phase2_checkpoint)
    parent_phase2_view3_id = (
        extract_parent_id_from_path(args.phase2_checkpoint_view3) if view3_enabled else None
    )
    parent_phase3_id = (
        extract_parent_id_from_path(args.inr_ft_init_checkpoint)
        if args.inr_ft_init_checkpoint
        else None
    )
    print(f"Parent Phase 1 ID: {parent_phase1_id}")
    print(f"Parent Phase 2 ID: {parent_phase2_id}")
    if view3_enabled:
        print(f"Parent Phase 2 ID (contrast3): {parent_phase2_view3_id}")
    if args.inr_ft_init_checkpoint:
        print(f"Parent Phase 3 ID (INR fine-tune init): {parent_phase3_id}")

    # MLflow setup
    mlflow_run_id = None
    mlflow_tracking_uri = None
    mlflow_experiment_name = args.mlflow_experiment or config.SETTINGS.PROJECT_NAME
    if args.logging:
        if mlflow is None:
            print("mlflow is not installed -> skipping MLflow logging")
            args.logging = False
        else:
            print("MLflow logging enabled")
            try:
                mlflow_tracking_uri = resolve_mlflow_tracking_uri(args.mlflow_tracking_uri)
                mlflow.set_tracking_uri(mlflow_tracking_uri)
                mlflow.set_experiment(mlflow_experiment_name)

                run_name = args.mlflow_run_name or unique_id
                run_tags = {
                    "unique_experiment_id": unique_id,
                    "parent_phase1_id": str(parent_phase1_id) if parent_phase1_id else "none",
                    "parent_phase2_id": str(parent_phase2_id) if parent_phase2_id else "none",
                    "subject_id": str(config.DATASET.SUBJECT_ID),
                    "script_name": "phase3_mixed_training.py",
                    "progressive_hash_unlock": str(args.progressive_hash_unlock),
                }
                if view3_enabled:
                    run_tags["phase3_3view"] = "true"
                    run_tags["parent_phase2_view3_id"] = (
                        str(parent_phase2_view3_id) if parent_phase2_view3_id else "none"
                    )
                else:
                    run_tags["phase3_only"] = "true"
                if args.inr_finetune:
                    run_tags["inr_finetune"] = "true"
                    run_tags["parent_phase3_id"] = (
                        str(parent_phase3_id) if parent_phase3_id else "none"
                    )
                mlflow.start_run(run_name=run_name, tags=run_tags)

                active_run = mlflow.active_run()
                mlflow_run_id = active_run.info.run_id if active_run else None

                # Log parameters
                mlflow_params = {
                    "unique_id": unique_id,
                    "parent_phase1_id": parent_phase1_id if parent_phase1_id else "none",
                    "parent_phase2_id": parent_phase2_id if parent_phase2_id else "none",
                    "subject_id": config.DATASET.SUBJECT_ID,
                    "batch_size": config.TRAINING.BATCH_SIZE,
                    "psf": args.psf,
                    "psf_num_taps": args.psf_num_taps,
                    "psf_fwhm_factor": args.psf_fwhm_factor,
                    "psf_slice_thickness_mm": args.psf_slice_thickness_mm,
                    "amp": args.amp,
                    "generation_epochs": config.TRAINING.generation_epochs,
                    "learning_rate": config.TRAINING.LR,
                    "clamp_coords": args.clamp_coords,
                    "hash_n_levels": args.hash_n_levels,
                    "hash_n_features_per_level": args.hash_n_features_per_level,
                    "hash_log2_size": args.hash_log2_size,
                    "hash_base_resolution": args.hash_base_resolution,
                    "hash_per_level_scale": args.hash_per_level_scale,
                    "concat_coords": args.concat_coords,
                    "progressive_hash_unlock": args.progressive_hash_unlock,
                    "hash_unlock_end_fraction": args.hash_unlock_end_fraction,
                    "loss_type": config.TRAINING.LOSS,
                    "disable_early_stopping": args.disable_early_stopping,
                    "phase1_checkpoint": args.phase1_checkpoint,
                    "phase2_checkpoint": args.phase2_checkpoint,
                    "seed": config.TRAINING.SEED,
                }
                if view3_enabled:
                    mlflow_params.update({
                        "parent_phase2_view3_id": parent_phase2_view3_id
                        if parent_phase2_view3_id
                        else "none",
                        "phase2_checkpoint_view3": args.phase2_checkpoint_view3,
                        "lr_contrast3": lr_contrast3,
                        "w_contrast1": W_CONTRAST1,
                        "w_contrast2": W_CONTRAST2,
                        "w_contrast3": W_CONTRAST3,
                    })
                if args.inr_finetune:
                    mlflow_params.update(finetune_params(args))
                mlflow.log_params({k: str(v) for k, v in mlflow_params.items()})
            except Exception as e:
                print(f"MLflow setup failed ({e}) -> skipping MLflow logging")
                try:
                    if mlflow.active_run() is not None:
                        mlflow.end_run()
                except Exception:
                    pass
                mlflow_run_id = None
                mlflow_tracking_uri = None
                args.logging = False

    # Create output directories (3-view runs get a _3view suffix)
    view3_tag = "_3view" if view3_enabled else ""
    if args.output_dir:
        # Create Phase 3 subdirectory within provided output_dir
        phase_dirname = ("phase3_3view" if view3_enabled else "phase3") + ft_tag
        exp_base_dir = os.path.join(args.output_dir, f"{phase_dirname}_{unique_id}")
    else:
        exp_base_dir = f"runs/{unique_id}"
    proj_short = shorten_project_name(config.SETTINGS.PROJECT_NAME)

    hash_tag = f"hash_L{args.hash_n_levels}_F{args.hash_n_features_per_level}"
    if args.concat_coords:
        hash_tag += "_cat"

    es_suffix = (
        "_es"
        if hasattr(config.TRAINING, "EARLY_STOPPING")
        and config.TRAINING.EARLY_STOPPING.ENABLED
        else ""
    )
    weight_subdir = f"{hash_tag}_{proj_short}_w{es_suffix}{view3_tag}{ft_tag}"
    image_subdir = f"{hash_tag}_{proj_short}_img{es_suffix}{view3_tag}{ft_tag}"

    weight_dir = os.path.join(exp_base_dir, weight_subdir)
    image_dir = os.path.join(exp_base_dir, image_subdir)

    pathlib.Path(weight_dir).mkdir(parents=True, exist_ok=True)
    pathlib.Path(image_dir).mkdir(parents=True, exist_ok=True)

    # Log experiment details to central CSV
    csv_fieldnames = [
        "unique_id",
        "timestamp",
        "script_name",
        "parent_phase1_id",
        "parent_phase2_id",
        "parent_phase2_view3_id",
        "subject_id",
        "lr_contrast1",
        "lr_contrast2",
        "lr_contrast3",
        "learning_rate",
        "batch_size",
        "psf",
        "psf_num_taps",
        "psf_fwhm_factor",
        "psf_slice_thickness_mm",
        "amp",
        "generation_epochs",
        "clamp_coords",
        "hash_n_levels",
        "hash_n_features_per_level",
        "hash_log2_size",
        "hash_base_resolution",
        "hash_per_level_scale",
        "concat_coords",
        "progressive_hash_unlock",
        "hash_unlock_end_fraction",
        "loss_type",
        "mlflow_run_id",
        "mlflow_tracking_uri",
        "mlflow_experiment",
        "weight_dir",
        "image_dir",
        "config_path",
        "phase1_checkpoint",
        "phase2_checkpoint",
        "phase2_checkpoint_view3",
        "seed",
        "early_stopping",
        "device",
        "notes",
    ]

    exp_log_data = {
        "unique_id": unique_id,
        "timestamp": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
        "script_name": "phase3_mixed_training.py",
        "parent_phase1_id": parent_phase1_id if parent_phase1_id else "N/A",
        "parent_phase2_id": parent_phase2_id if parent_phase2_id else "N/A",
        "parent_phase2_view3_id": parent_phase2_view3_id if parent_phase2_view3_id else "N/A",
        "subject_id": config.DATASET.SUBJECT_ID,
        "lr_contrast1": config.DATASET.LR_CONTRAST1,
        "lr_contrast2": config.DATASET.LR_CONTRAST2,
        "lr_contrast3": lr_contrast3 if lr_contrast3 else "N/A",
        "learning_rate": config.TRAINING.LR,
        "batch_size": config.TRAINING.BATCH_SIZE,
        "psf": args.psf,
        "psf_num_taps": args.psf_num_taps,
        "psf_fwhm_factor": args.psf_fwhm_factor,
        "psf_slice_thickness_mm": args.psf_slice_thickness_mm,
        "amp": args.amp,
        "generation_epochs": config.TRAINING.generation_epochs,
        "clamp_coords": args.clamp_coords,
        "hash_n_levels": args.hash_n_levels,
        "hash_n_features_per_level": args.hash_n_features_per_level,
        "hash_log2_size": args.hash_log2_size,
        "hash_base_resolution": args.hash_base_resolution,
        "hash_per_level_scale": args.hash_per_level_scale,
        "concat_coords": args.concat_coords,
        "progressive_hash_unlock": args.progressive_hash_unlock,
        "hash_unlock_end_fraction": args.hash_unlock_end_fraction,
        "loss_type": config.TRAINING.LOSS,
        "mlflow_run_id": mlflow_run_id,
        "mlflow_tracking_uri": mlflow_tracking_uri,
        "mlflow_experiment": mlflow_experiment_name,
        "weight_dir": weight_dir,
        "image_dir": image_dir,
        "config_path": args.config,
        "phase1_checkpoint": args.phase1_checkpoint,
        "phase2_checkpoint": args.phase2_checkpoint,
        "phase2_checkpoint_view3": args.phase2_checkpoint_view3
        if view3_enabled
        else "N/A",
        "seed": config.TRAINING.SEED,
        "early_stopping": config.TRAINING.EARLY_STOPPING.ENABLED
        if hasattr(config.TRAINING, "EARLY_STOPPING")
        else False,
        "device": str(device),
        "notes": "phase3_3view_mixed_training_freenerf"
        if view3_enabled
        else "phase3_mixed_training_freenerf",
    }

    pathlib.Path("runs").mkdir(exist_ok=True)
    csv_path = (
        "runs/experiment_log_phase3_3view_freenerf.csv"
        if view3_enabled
        else "runs/experiment_log_phase3_freenerf.csv"
    )
    if args.inr_finetune:
        # Own CSV: the extra columns would misalign rows in the regular one.
        csv_path = csv_path.replace("_freenerf.csv", "_inrft_freenerf.csv")
        csv_fieldnames = csv_fieldnames + ["parent_phase3_id"] + list(finetune_params(args))
        exp_log_data.update(finetune_params(args))
        exp_log_data["parent_phase3_id"] = parent_phase3_id if parent_phase3_id else "N/A"
        exp_log_data["notes"] += ft_tag
    if not safe_append_to_csv(csv_path, exp_log_data, csv_fieldnames):
        print(f"Warning: Could not write to central CSV, saving metadata to {exp_base_dir}/metadata.json")
        with open(os.path.join(exp_base_dir, "metadata.json"), "w") as f:
            json.dump(exp_log_data, f, indent=2)

    # Save full config snapshot
    config_snapshot = {
        "unique_id": unique_id,
        "parent_phase1_id": parent_phase1_id,
        "parent_phase2_id": parent_phase2_id,
        "parent_phase2_view3_id": parent_phase2_view3_id,
        "timestamp": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
        "args": vars(args),
        "config": config_dict,
        "mlflow_info": {
            "run_id": mlflow_run_id,
            "tracking_uri": mlflow_tracking_uri,
            "experiment": mlflow_experiment_name,
        },
    }
    with open(os.path.join(exp_base_dir, "config_snapshot.json"), "w") as f:
        json.dump(config_snapshot, f, indent=2)

    # Log config artifacts to MLflow
    if args.logging and mlflow is not None and mlflow.active_run() is not None:
        mlflow.set_tags({
            "weight_dir": weight_dir,
            "image_dir": image_dir,
            "config_path": args.config,
        })
        mlflow.log_dict(config_snapshot, "config_snapshot.json")
        mlflow.log_dict(config_dict, "config_dict.json")
        try:
            mlflow.log_artifact(args.config, artifact_path="config")
        except (OSError, ValueError):
            pass

    # Seeding
    torch.manual_seed(config.TRAINING.SEED)
    np.random.seed(config.TRAINING.SEED)

    # Load dataset
    dataset = MultiViewDataset(
        image_dir=config.SETTINGS.DIRECTORY,
        name=config.SETTINGS.PROJECT_NAME,
        subject_id=config.DATASET.SUBJECT_ID,
        contrast1_LR_str=config.DATASET.LR_CONTRAST1,
        contrast2_LR_str=config.DATASET.LR_CONTRAST2,
        intensity_normalization=getattr(config.DATASET, "INTENSITY_NORMALIZATION", "global"),
        intensity_clip_percentile=getattr(config.DATASET, "INTENSITY_CLIP_PERCENTILE", None),
    )

    # Third view: a second dataset whose "contrast2" slot holds contrast3, with
    # the primary normalization forced on it. Its phase 2 checkpoint must have
    # been trained in the same frame (phase 2 --reference_contrast2).
    dataset_view3 = None
    if view3_enabled:
        dataset_view3 = MultiViewDataset(
            image_dir=config.SETTINGS.DIRECTORY,
            name=config.SETTINGS.PROJECT_NAME,
            subject_id=config.DATASET.SUBJECT_ID,
            contrast1_LR_str=config.DATASET.LR_CONTRAST1,
            contrast2_LR_str=lr_contrast3,
            coordinates_minmax=dataset.coordinates_minmax,
            intensity_minmax=(dataset.intensity_min, dataset.intensity_max),
            intensity_normalization=getattr(
                config.DATASET, "INTENSITY_NORMALIZATION", "global"
            ),
            intensity_clip_percentile=getattr(
                config.DATASET, "INTENSITY_CLIP_PERCENTILE", None
            ),
        )
        _check_dataset_alignment(dataset, dataset_view3)
        if str(dataset.lr_contrast1) != str(dataset_view3.lr_contrast1):
            raise RuntimeError(
                "dataset and dataset_view3 must anchor to the same fixed contrast1 "
                f"file, got {dataset.lr_contrast1} vs {dataset_view3.lr_contrast1}."
            )

    output_size = 1

    # Initialize hash grid encoder with progressive unlock support
    input_mapper = HashEncoderWrapper(
        n_levels=args.hash_n_levels,
        n_features_per_level=args.hash_n_features_per_level,
        log2_hashmap_size=args.hash_log2_size,
        base_resolution=args.hash_base_resolution,
        per_level_scale=args.hash_per_level_scale,
        concat_coords=args.concat_coords,
        input_range=(-1, 1),
        progressive_unlock=args.progressive_hash_unlock,
        unlock_end_fraction=args.hash_unlock_end_fraction,
        image_training_backend=image_hash_backend,
        image_skip_locked_levels=getattr(
            config.TRAINING, "IMAGE_SKIP_LOCKED_LEVELS", False
        ),
        image_inference_backend=getattr(
            getattr(config, "INFERENCE", None), "IMAGE_HASH_BACKEND", "torch"
        ),
        image_training_reduction=hash_receipt.get("image_hash_reduction", "atomic"),
    ).to(device)
    input_size = input_mapper.output_dim

    print(f"Hash grid encoder initialized:")
    print(f"  - Levels: {args.hash_n_levels}")
    print(f"  - Features per level: {args.hash_n_features_per_level}")
    print(f"  - Concat coords: {args.concat_coords}")
    print(f"  - Output dimension: {input_size}")
    print(f"  - Progressive unlock: {args.progressive_hash_unlock}")
    if args.progressive_hash_unlock:
        print(f"  - Unlock end fraction: {args.hash_unlock_end_fraction}")

    # Initialize image generation model
    if config.GENERATION_MODEL.TYPE == "mlp":
        model = MLPv1(
            input_size=input_size,
            output_size=output_size,
            hidden_size=1024,
            num_layers=4,
            dropout=0,
        )
    elif config.GENERATION_MODEL.TYPE == "siren":
        model = networks.Siren([3, 1024, 1024, 1024, 1024, 1], True, 15)
    else:
        raise ValueError(f"Unknown generation model type: {config.GENERATION_MODEL.TYPE}")

    # Initialize loss function
    if config.TRAINING.LOSS == "L1Loss":
        criterion = nn.L1Loss()
    elif config.TRAINING.LOSS == "MSELoss":
        criterion = nn.MSELoss()
    else:
        criterion = nn.MSELoss()  # default

    # Initialize registration model(s)
    if not hasattr(config, "REGISTRATION_MODEL"):
        raise ValueError("REGISTRATION_MODEL must be defined in config for Phase 3")
    rotation_param = _build_registration_model(config, device)
    rotation_param_view3 = (
        _build_registration_model(config, device) if view3_enabled else None
    )

    # Build compact model name
    gen_tag = "mlp"
    if config.GENERATION_MODEL.TYPE == "siren":
        gen_tag = "siren"
    elif config.GENERATION_MODEL.TYPE not in ("mlp",):
        gen_tag = str(config.GENERATION_MODEL.TYPE)

    reg_tag = "reg"
    if config.REGISTRATION_MODEL.TYPE == "siren":
        reg_tag = "reg-siren"
    elif config.REGISTRATION_MODEL.TYPE == "mlp":
        reg_tag = "reg-mlp"
    else:
        reg_tag = f"reg-{config.REGISTRATION_MODEL.TYPE}"

    loss_tag = build_loss_tag(config)
    model_name = (
        f"{config.DATASET.SUBJECT_ID}_"
        f"proj-{proj_short}_"
        f"{hash_tag}_"
        f"{gen_tag}_"
        f"{reg_tag}_"
        f"{loss_tag}_"
        f"b{config.TRAINING.BATCH_SIZE}"
        f"{view3_tag}"
    )

    # Print parameter counts
    print(f"Number of MLP parameters {sum(p.numel() for p in model.parameters())}")
    print(f"Number of hash encoder parameters {sum(p.numel() for p in input_mapper.parameters())}")
    print(f"Number of registration parameters {sum(p.numel() for p in rotation_param.parameters())}")
    if view3_enabled:
        print(
            "Number of registration parameters (contrast3) "
            f"{sum(p.numel() for p in rotation_param_view3.parameters())}"
        )

    # Move model to device
    model = model.to(device)

    ################ LOAD CHECKPOINTS #######################
    print("=" * 60)
    print(f"Loading Phase 1 checkpoint: {args.phase1_checkpoint}")
    model.load_state_dict(torch.load(args.phase1_checkpoint, map_location=device, weights_only=False))

    hash_ckpt = hash_ckpt_for(args.phase1_checkpoint)
    if os.path.exists(hash_ckpt):
        input_mapper.load_state_dict(torch.load(hash_ckpt, map_location=device, weights_only=False))
        print(f"Loaded hash encoder from: {hash_ckpt}")
    else:
        print(f"Warning: Hash encoder checkpoint not found at {hash_ckpt}; using initialized weights.")

    print(f"Loading Phase 2 checkpoint: {args.phase2_checkpoint}")
    rotation_param.load_state_dict(torch.load(args.phase2_checkpoint, map_location=device, weights_only=False))

    if view3_enabled:
        print(f"Loading Phase 2 checkpoint (contrast3): {args.phase2_checkpoint_view3}")
        rotation_param_view3.load_state_dict(
            torch.load(args.phase2_checkpoint_view3, map_location=device, weights_only=False)
        )
    print("=" * 60)

    ################ PHASE 3: MIXED TRAINING #######################
    generation_epochs = config.TRAINING.generation_epochs
    print("=" * 60)
    print("Starting Phase 3 Mixed Generation Training...")
    print(f"  Epochs: {generation_epochs}")
    print(f"  Batch size: {config.TRAINING.BATCH_SIZE}")
    print(f"  Learning rate: {config.TRAINING.LR * 3}")
    print(f"  Loss: {config.TRAINING.LOSS}")
    if args.progressive_hash_unlock:
        print(f"  Progressive hash unlock: enabled (end fraction: {args.hash_unlock_end_fraction})")
    print("=" * 60)

    # One PSF per acquired view, each from its own LR affine.
    psf1 = _build_psf(dataset.get_affine1(), dataset.coordinates_minmax,
                      config.DATASET.LR_CONTRAST1)
    psf2 = _build_psf(dataset.get_affine2(), dataset.coordinates_minmax,
                      config.DATASET.LR_CONTRAST2)
    # dataset_view3 shares the primary coordinates_minmax.
    psf3 = (
        _build_psf(dataset_view3.get_affine2(), dataset.coordinates_minmax, lr_contrast3)
        if view3_enabled
        else None
    )

    amp_enabled, amp_dtype, amp_reason = amp_utils.resolve_amp(args.amp, device)
    grad_scaler = amp_utils.make_grad_scaler(amp_enabled, amp_dtype)
    if amp_enabled:
        print(f"Mixed precision: {amp_dtype} -- {amp_reason}. "
              "Coordinates, registration warp and hash encoder stay fp32.")
    else:
        print(f"Mixed precision: off -- {amp_reason}.")

    params_img = list(model.parameters()) + list(input_mapper.parameters())
    optimizer_img = build_image_optimizer(
        params_img, config, device, lr=config.TRAINING.LR * 3
    )

    # Initialize scheduler
    scheduler_img = torch.optim.lr_scheduler.CosineAnnealingLR(
        optimizer=optimizer_img, T_max=generation_epochs
    )

    # Initialize early stopping for mixed training phase
    early_stopping_enabled = (
        hasattr(config.TRAINING, "EARLY_STOPPING")
        and config.TRAINING.EARLY_STOPPING.ENABLED
    )
    if early_stopping_enabled:
        es_delta_fraction_mix = getattr(
            config.TRAINING.EARLY_STOPPING,
            "DELTA_FRACTION",
            config.TRAINING.EARLY_STOPPING.DELTA,
        )
        early_stop_mix = EarlyStopping(
            patience=config.TRAINING.EARLY_STOPPING.PATIENCE_FINAL
            if hasattr(config.TRAINING.EARLY_STOPPING, "PATIENCE_FINAL")
            else config.TRAINING.EARLY_STOPPING.PATIENCE,
            delta_fraction=es_delta_fraction_mix,
            mode="min",
            verbose=config.TRAINING.EARLY_STOPPING.VERBOSE,
        )
        # Track best weights in memory (save only once at early stop)
        best_model_state = None
        best_hash_state = None
        best_epoch = None

    # Freeze registration model(s)
    rotation_param_eval = rotation_param.eval()
    for param in rotation_param_eval.parameters():
        param.requires_grad = False

    rotation_param_view3_eval = None
    if view3_enabled:
        rotation_param_view3_eval = rotation_param_view3.eval()
        for param in rotation_param_view3_eval.parameters():
            param.requires_grad = False

    # Frozen coordinate-space registrations: warp each moving view's PSF taps
    # once here (needs device batching).
    fuse_views = _warps_coordinates(config)
    prewarped = fuse_views and getattr(config.TRAINING, "DEVICE_BATCHING", False)
    warped2 = warped3 = None
    if prewarped:
        warped2 = _precompute_warped_taps(
            config, args, psf2, rotation_param_eval, dataset.data2, device
        )
        if view3_enabled:
            warped3 = _precompute_warped_taps(
                config, args, psf3, rotation_param_view3_eval, dataset_view3.data2, device
            )
        print(f"Precomputed frozen-registration warped taps: {tuple(warped2.shape)} per moving view")

    # Load training data
    train_dataloader = build_training_batches(dataset, config, device, data2=warped2)
    # The contrast3 loader has a different length, so it is cycled (and must be shuffled).
    train_dataloader_view3 = (
        build_training_batches(dataset_view3, config, device, data2=warped3)
        if view3_enabled
        else None
    )

    decoder = build_training_decoder(model, config)

    def _decode(enc):
        # Decode under autocast (see sims_mri.amp); fp32 output for the loss.
        with amp_utils.autocast(amp_enabled, amp_dtype, device):
            return decoder(enc).float()

    # Track the actual saved checkpoint epoch
    saved_checkpoint_epoch = generation_epochs - 1  # default to final epoch

    num_batches = len(train_dataloader)

    # Compute total steps for progressive unlock
    total_steps = generation_epochs * num_batches

    # Iterator of the cycled contrast3 loader.
    view3_state = {"iter": None}

    def reset_view3_iter():
        view3_state["iter"] = iter(train_dataloader_view3) if view3_enabled else None

    def batch_losses(d1, d2):
        """One batch's ``(loss, loss_mse1, loss_mse2, loss_mse3)``.

        `loss` is None when no view has foreground samples. Shared by the main
        loop and the INR fine-tune.
        """
        data1, label1 = d1
        data2, label2 = d2

        # Excludes both padding and background (both are -1 after normalization)
        contrast1_mask = label1[:, 0] != -1.0
        contrast1_labels = label1[contrast1_mask, 0]
        contrast1_labels = contrast1_labels.reshape(-1, 1).to(device=device)
        contrast1_data = data1[contrast1_mask, :].to(device=device)

        contrast2_mask = label2[:, 0] != -1.0
        contrast2_labels = label2[contrast2_mask, 0]
        contrast2_labels = contrast2_labels.reshape(-1, 1).to(device=device)
        contrast2_data = data2[contrast2_mask, :].to(device=device)

        contrast3_labels = None
        contrast3_data = None
        if view3_enabled:
            try:
                _, d3 = next(view3_state["iter"])
            except StopIteration:
                view3_state["iter"] = iter(train_dataloader_view3)
                _, d3 = next(view3_state["iter"])
            data3, label3 = d3
            contrast3_mask = label3[:, 0] != -1.0
            contrast3_labels = label3[contrast3_mask, 0]
            contrast3_labels = contrast3_labels.reshape(-1, 1).to(device=device)
            contrast3_data = data3[contrast3_mask, :].to(device=device)

        if fuse_views:
            # PSF offsets in the acquisition frame, then the frozen warp.
            views = [
                (psf1, contrast1_data, contrast1_labels, None),
                (psf2, contrast2_data, contrast2_labels, rotation_param_eval),
            ]
            if view3_enabled:
                views.append(
                    (psf3, contrast3_data, contrast3_labels, rotation_param_view3_eval)
                )
            views = [
                (psf, _view_queries(config, args, psf, data, reg, prewarped), labels)
                for psf, data, labels, reg in views
            ]
            loss_mse1, loss_mse2, *rest = _fused_view_losses(
                views, input_mapper, _decode, criterion
            )
            loss_mse3 = rest[0] if rest else None
        else:
            def query1(coords):
                return _decode(input_mapper(coords))

            # Encoding-space registration: one encoder call per view.
            def query2(coords):
                return _decode(
                    _apply_registration(
                        config, args, input_mapper, rotation_param_eval, coords
                    )
                )

            def query3(coords):
                return _decode(
                    _apply_registration(
                        config, args, input_mapper, rotation_param_view3_eval, coords
                    )
                )

            def _view_loss(psf, data, labels, query):
                """One view's loss, or None without foreground samples."""
                if labels.numel() == 0:
                    return None
                target = psf(data, query) if psf is not None else query(data)
                return criterion(target, labels)

            loss_mse1 = _view_loss(psf1, contrast1_data, contrast1_labels, query1)
            loss_mse2 = _view_loss(psf2, contrast2_data, contrast2_labels, query2)
            loss_mse3 = (
                _view_loss(psf3, contrast3_data, contrast3_labels, query3)
                if view3_enabled
                else None
            )

        if view3_enabled:
            terms = [
                (W_CONTRAST1, loss_mse1),
                (W_CONTRAST2, loss_mse2),
                (W_CONTRAST3, loss_mse3),
            ]
        else:
            # Plain unweighted sum in 2-view mode.
            terms = [(1.0, loss_mse1), (1.0, loss_mse2)]
        present = [(w, t) for w, t in terms if t is not None]
        if not present:
            return None, loss_mse1, loss_mse2, loss_mse3
        # Not renormalised when a view drops out of a batch.
        loss = sum(w * t for w, t in present)
        return loss, loss_mse1, loss_mse2, loss_mse3

    # --inr-ft-init-checkpoint: start from a finished phase 3 run and skip to the fine-tune.
    stage1_epochs = generation_epochs
    if args.inr_ft_init_checkpoint:
        print(f"Loading stage-1 checkpoint (regular training skipped): {args.inr_ft_init_checkpoint}")
        model.load_state_dict(
            torch.load(args.inr_ft_init_checkpoint, map_location=device, weights_only=False)
        )
        input_mapper.load_state_dict(
            torch.load(hash_ckpt_for(args.inr_ft_init_checkpoint), map_location=device,
                       weights_only=False)
        )
        saved_checkpoint_epoch = saved_epoch_from_ckpt(args.inr_ft_init_checkpoint)
        stage1_epochs = 0

    model.train()

    for epoch in range(stage1_epochs):
        epoch_metrics = {}

        model_name_epoch = f"{model_name}_e{int(epoch)}_model.pt"
        model_path = os.path.join(weight_dir, model_name_epoch)
        print(f"Training mixed generation model: epoch {epoch}")

        loss_epoch = 0.0
        start = time.time()

        reset_view3_iter()

        for batch_idx, (d1, d2) in enumerate(train_dataloader):
            # Set training progress for progressive hash unlock
            current_step = epoch * num_batches + batch_idx
            input_mapper.set_training_progress(current_step / total_steps)

            batch_metrics = {}

            loss, loss_mse1, loss_mse2, loss_mse3 = batch_losses(d1, d2)
            if loss is None:
                continue

            optimizer_img.zero_grad()
            amp_utils.step(optimizer_img, loss, grad_scaler)

            if args.logging:
                # One CUDA sync for all scalars; skipped views log nothing.
                logged = [
                    (name, term)
                    for name, term in (
                        ("mix_loss_mse1", loss_mse1),
                        ("mix_loss_mse2", loss_mse2),
                        ("mix_loss_mse3", loss_mse3),
                    )
                    if term is not None
                ]
                values = torch.stack(
                    [loss.detach()] + [term.detach() for _, term in logged]
                ).tolist()
                loss_batch = values[0]
                view_values = dict(zip((name for name, _ in logged), values[1:]))
            else:
                loss_batch = loss.item()
            loss_epoch += loss_batch

            if args.logging:
                mix_step = epoch * num_batches + batch_idx
                batch_metrics["mix_batch_loss"] = loss_batch
                batch_metrics.update(view_values)

                # Log progressive hash unlock metrics
                if args.progressive_hash_unlock:
                    level_weights = input_mapper.compute_level_weights()
                    active_levels = (level_weights > 0.5).sum().item()
                    batch_metrics.update({
                        "hash_unlock_progress": current_step / total_steps,
                        "hash_active_levels": active_levels,
                    })

                mlflow_log_metrics(mlflow, batch_metrics, step=mix_step)

        epoch_time = time.time() - start

        lr = optimizer_img.param_groups[0]["lr"]
        avg_loss = loss_epoch / num_batches

        if args.logging:
            epoch_metrics.update({"mix_epoch_no": epoch})
            epoch_metrics.update({"mix_epoch_time": epoch_time})
            epoch_metrics.update({"mix_epoch_loss": loss_epoch})
            epoch_metrics.update({"mix_avg_loss": avg_loss})
            epoch_metrics.update({"mix_lr": lr})
            mlflow_log_metrics(mlflow, epoch_metrics, step=epoch)

        scheduler_img.step()

        # Check early stopping (no intermediate saves - only final checkpoint)
        if early_stopping_enabled:
            # Call early stopping first to update its state
            should_stop = early_stop_mix(avg_loss)

            # Track best weights in memory when loss improves
            if early_stop_mix.improved:
                best_epoch = epoch
                best_model_state = snapshot_best_state(
                    model, on_device=best_state_on_device
                )
                best_hash_state = snapshot_best_state(
                    input_mapper, on_device=best_state_on_device
                )

            if should_stop:
                print(f"Early stopping triggered at epoch {epoch}")
                print(f"  Best loss was at epoch {best_epoch} (loss: {early_stop_mix.best_loss:.6f})")
                if args.logging:
                    mlflow_log_metrics(mlflow, {"mix_early_stop_epoch": epoch}, step=epoch)
                    mlflow_log_metrics(mlflow, {"mix_best_epoch": best_epoch}, step=epoch)

                # Save the BEST weights once
                saved_checkpoint_epoch = best_epoch
                best_model_path = os.path.join(weight_dir, f"{model_name}_e{best_epoch}_model_mix.pt")
                best_hash_path = hash_ckpt_for(best_model_path)
                torch.save(
                    checkpoint_state(best_model_state, portable=best_state_on_device),
                    best_model_path,
                )
                torch.save(
                    checkpoint_state(best_hash_state, portable=best_state_on_device),
                    best_hash_path,
                )

                # Load best weights back into models for inference
                model.load_state_dict(best_model_state)
                input_mapper.load_state_dict(best_hash_state)
                break

        # Save checkpoint at final epoch (only if we didn't early stop)
        if epoch == (generation_epochs - 1):
            mix_ckpt_path = model_path.replace(".pt", "_mix.pt")
            torch.save(model.state_dict(), mix_ckpt_path)
            torch.save(input_mapper.state_dict(), hash_ckpt_for(mix_ckpt_path))
            saved_checkpoint_epoch = epoch

    ################ INR fine-tune with the PSF fixed (opt-in) #######################
    if args.inr_finetune:
        run_inr_finetune(
            args=args, config=config, device=device,
            batches=train_dataloader,
            batch_loss=lambda d1, d2: batch_losses(d1, d2)[0],
            model=model, input_mapper=input_mapper,
            progress=held_progress(saved_checkpoint_epoch, generation_epochs),
            amp_enabled=amp_enabled, amp_dtype=amp_dtype,
            logging=args.logging, mlflow=mlflow, on_epoch_start=reset_view3_iter,
        )
        ft_model_path = os.path.join(
            weight_dir, f"{model_name}_e{saved_checkpoint_epoch}{ft_tag}_model_mix.pt"
        )
        torch.save(model.state_dict(), ft_model_path)
        torch.save(input_mapper.state_dict(), hash_ckpt_for(ft_model_path))
        print(f"Saved fine-tuned checkpoint: {ft_model_path}")

    # Raises if any step silently fell back to the Torch path.
    if image_hash_backend == "triton":
        print(
            "SIMS_MRI_IMAGE_HASH "
            + json.dumps(completed_image_hash_audit(input_mapper), sort_keys=True)
        )

    # Use actual saved epoch for naming
    final_epoch = saved_checkpoint_epoch

    ################ INFERENCE for final output #######################
    print("=" * 60)
    print("Running Phase 3 Inference...")
    print("=" * 60)

    infer_batch_size = inference_batch_size(config)

    model.eval()
    (out_affine_gt, out_loader_gt, out_image_gt, out_dim_xyz_gt) = get_image_frame(
        dataset, config, batch_size=infer_batch_size, input_idx=0
    )
    (out_affine1, out_loader1, out_image1, out_dim_xyz1) = get_image_frame(
        dataset, config, batch_size=infer_batch_size, input_idx=1
    )
    (out_affine2, out_loader2, out_image2, out_dim_xyz2) = get_image_frame(
        dataset, config, batch_size=infer_batch_size, input_idx=2
    )
    out_affine3 = out_loader3 = out_image3 = out_dim_xyz3 = None
    if view3_enabled:
        # input_idx=2 on dataset_view3 gives the contrast3 acquisition frame.
        (out_affine3, out_loader3, out_image3, out_dim_xyz3) = get_image_frame(
            dataset_view3, config, batch_size=infer_batch_size, input_idx=2
        )

    # Generate groundtruth frame output
    with torch.no_grad():
        for batch_idx, (d_gt) in enumerate(out_loader_gt):
            data1 = d_gt.to(device)
            data1 = input_mapper(data1)

            output1 = model(data1)
            out_image_gt[
                batch_idx * infer_batch_size : (
                    batch_idx * infer_batch_size + len(output1)
                ),
                :,
            ] = output1.cpu().detach().numpy()

    # Generate contrast1 frame output
    with torch.no_grad():
        for batch_idx, (data) in enumerate(out_loader1):
            data1 = data.to(device)
            data1 = input_mapper(data1)

            output1 = model(data1)
            out_image1[
                batch_idx * infer_batch_size : (
                    batch_idx * infer_batch_size + len(output1)
                ),
                :,
            ] = output1.cpu().detach().numpy()

    # Generate the registered views' frame outputs (contrast2, and contrast3 in
    # 3-view mode)
    def _infer_registered(out_loader, out_image, rotation_param_frozen):
        with torch.no_grad():
            for batch_idx, (data) in enumerate(out_loader):
                coords = data.to(device)
                enc = _apply_registration(
                    config, args, input_mapper, rotation_param_frozen, coords
                )
                output = model(enc)
                out_image[
                    batch_idx * infer_batch_size : (
                        batch_idx * infer_batch_size + len(output)
                    ),
                    :,
                ] = output.cpu().detach().numpy()

    _infer_registered(out_loader2, out_image2, rotation_param_eval)
    if view3_enabled:
        _infer_registered(out_loader3, out_image3, rotation_param_view3_eval)

    skull_stripped = getattr(config.DATASET, "SKULL_STRIPPED", False)
    intensity_min, intensity_max = dataset.get_intensity_minmax()

    def _save_output(out_image, out_dim_xyz, out_affine, fg_mask, out_name):
        label_arr = np.array(out_image, dtype=np.float32)
        x_dim, y_dim, z_dim = out_dim_xyz
        model_intensities = rescale_for_nifti(
            label_arr, skull_stripped, intensity_min, intensity_max
        )
        if fg_mask is not None:
            model_intensities[~fg_mask.reshape(-1, 1)] = 0.0
        img = output_nifti(
            model_intensities.reshape((x_dim, y_dim, z_dim)), out_affine, skull_stripped
        )
        out_path = os.path.join(image_dir, out_name)
        nib.save(img, out_path)
        print(f"Saved: {out_path}")

    # Foreground mask on the output grid: the LR resampled onto it.
    fg_mask_gt = (
        lr_on_output_grid(str(dataset.lr_contrast1), config).flatten() > 0
        if skull_stripped
        else None
    )

    # Save groundtruth frame output
    _save_output(
        out_image_gt,
        out_dim_xyz_gt,
        out_affine_gt,
        fg_mask_gt,
        f"{model_name}_e{int(final_epoch)}{ft_tag}_mixed.nii.gz",
    )

    # Save contrast1 frame output
    _save_output(
        out_image1,
        out_dim_xyz1,
        out_affine1,
        dataset.get_foreground_mask1().numpy() if skull_stripped else None,
        f"{model_name}_e{int(final_epoch)}{ft_tag}_ct1_mixed.nii.gz",
    )

    # Save contrast2 frame output
    _save_output(
        out_image2,
        out_dim_xyz2,
        out_affine2,
        dataset.get_foreground_mask2().numpy() if skull_stripped else None,
        f"{model_name}_e{int(final_epoch)}{ft_tag}_ct2_mixed.nii.gz",
    )

    # Save contrast3 frame output
    if view3_enabled:
        _save_output(
            out_image3,
            out_dim_xyz3,
            out_affine3,
            dataset_view3.get_foreground_mask2().numpy() if skull_stripped else None,
            f"{model_name}_e{int(final_epoch)}{ft_tag}_ct3_mixed.nii.gz",
        )

    # Finish MLflow logging session
    if args.logging and mlflow is not None and mlflow.active_run() is not None:
        mlflow.end_run()
    overall_time = time.time() - overall_start_time

    if torch.cuda.is_available():
        peak_memory = torch.cuda.max_memory_allocated() / (1024 ** 3)
        print(f"Peak GPU memory: {peak_memory:.2f} GB")

    print("=" * 60)
    print("Phase 3 Mixed Generation Training Complete!")
    print(f"Total run time: {overall_time:.2f}s ({overall_time/60:.2f} min)")
    print(f"Experiment ID: {unique_id}")
    print(f"Parent Phase 1 ID: {parent_phase1_id}")
    print(f"Parent Phase 2 ID: {parent_phase2_id}")
    if view3_enabled:
        print(f"Parent Phase 2 ID (contrast3): {parent_phase2_view3_id}")
    print(f"Output directory: {exp_base_dir}")
    print(f"Weights directory: {weight_dir}")
    print(f"Images directory: {image_dir}")
    print(f"Final epoch: {final_epoch}")
    print("=" * 60)


def _cli():
    main(parse_args())


if __name__ == "__main__":
    _cli()
