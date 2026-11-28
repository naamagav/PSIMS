"""INR fine-tune with the PSF fixed, shared by phase 1 and phase 3.

Opt-in with ``--inr-finetune`` (or ``INR_FINETUNE.ENABLED``). With
``--inr-ft-init-checkpoint`` the regular training is skipped and the INR is
loaded from a finished run. The hash-unlock progress is held at its end value.
"""

import os
import re
import time

import torch

from sims_mri import amp as amp_utils
from sims_mri.experiment_utils import mlflow_log_metrics
from sims_mri.runtime_options import build_image_optimizer

# Added to run-directory, subdirectory and output-file names of fine-tuned runs.
INRFT_TAG = "_inrft"

# args attribute -> (INR_FINETUNE config key, default)
_DEFAULTS = {
    "inr_ft_epochs": ("EPOCHS", 5),
    "inr_ft_lr_factor": ("LR_FACTOR", 0.1),
}


def add_inr_finetune_args(parser):
    parser.add_argument("--inr-finetune", dest="inr_finetune", action="store_true",
                        default=None,
                        help="After the regular training, fine-tune the INR with the PSF fixed.")
    parser.add_argument("--inr-ft-epochs", type=int, default=None,
                        help="INR fine-tune epochs (default 5).")
    parser.add_argument("--inr-ft-lr-factor", type=float, default=None,
                        help="Peak LR as a fraction of the stage-1 peak LR "
                             "(TRAINING.LR * 3); cosine-annealed to 0 (default 0.1).")
    parser.add_argument("--inr-ft-init-checkpoint", type=str, default=None,
                        help="Skip the regular training: load the INR from this finished "
                             "checkpoint (*_model.pt / *_model_mix.pt, with its _hash sidecar).")


def resolve_inr_finetune_args(args, config):
    """Fill fine-tune args from INR_FINETUNE (CLI overrides config) and validate."""
    ft_cfg = getattr(config, "INR_FINETUNE", None)
    if args.inr_finetune is None:
        args.inr_finetune = bool(getattr(ft_cfg, "ENABLED", False)) if ft_cfg is not None else False
    for attr, (key, default) in _DEFAULTS.items():
        if getattr(args, attr) is None:
            setattr(args, attr, getattr(ft_cfg, key, default) if ft_cfg is not None else default)

    if args.inr_ft_init_checkpoint is not None and not args.inr_finetune:
        raise ValueError("--inr-ft-init-checkpoint requires --inr-finetune.")
    if not args.inr_finetune:
        return
    if args.inr_ft_epochs < 0:
        raise ValueError("--inr-ft-epochs must be >= 0.")
    if args.inr_ft_init_checkpoint is not None and not os.path.exists(args.inr_ft_init_checkpoint):
        raise FileNotFoundError(
            f"INR fine-tune init checkpoint not found: {args.inr_ft_init_checkpoint}"
        )


def finetune_params(args) -> dict:
    """The fine-tune settings, for CSV rows and MLflow params."""
    return {
        "inr_finetune": args.inr_finetune,
        "inr_ft_epochs": args.inr_ft_epochs,
        "inr_ft_lr_factor": args.inr_ft_lr_factor,
        "inr_ft_init_checkpoint": args.inr_ft_init_checkpoint,
    }


def saved_epoch_from_ckpt(path: str) -> int:
    """Epoch encoded in a checkpoint name (``..._e{N}_model.pt`` / ``_model_mix.pt``)."""
    match = re.search(r"_e(\d+)_model", os.path.basename(path))
    if match is None:
        raise ValueError(f"Cannot read the epoch from checkpoint name: {path}")
    return int(match.group(1))


def held_progress(saved_epoch: int, total_epochs: int) -> float:
    """Progressive-unlock progress at the end of the stage-1 epoch that was saved."""
    if total_epochs <= 0:
        return 1.0
    return min(1.0, (saved_epoch + 1) / total_epochs)


def run_inr_finetune(*, args, config, device, batches, batch_loss, model, input_mapper,
                     progress, amp_enabled, amp_dtype, logging=False, mlflow=None,
                     on_epoch_start=None):
    """Fine-tune the INR for ``args.inr_ft_epochs`` epochs (cosine LR, no early stop).

    ``batch_loss(d1, d2)`` returns the scalar loss, or None for a batch with no
    foreground samples. It must not touch the hash-unlock progress.
    """
    # .train() with the progress held: eval() would unlock every hash level.
    model.train()
    input_mapper.train()
    input_mapper.set_training_progress(progress)

    lr = config.TRAINING.LR * 3 * args.inr_ft_lr_factor
    print("=" * 60)
    print(f"INR fine-tune: {args.inr_ft_epochs} epochs, "
          f"{'PSF fixed' if args.psf else 'no PSF'} (peak lr {lr:.3g}, cosine)")
    print(f"  Hash-unlock progress held at {progress:.4f}")
    print("=" * 60)

    params = list(model.parameters()) + list(input_mapper.parameters())
    optimizer = build_image_optimizer(params, config, device, lr=lr)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
        optimizer=optimizer, T_max=max(args.inr_ft_epochs, 1)
    )
    scaler = amp_utils.make_grad_scaler(amp_enabled, amp_dtype)
    num_batches = len(batches)

    for epoch in range(args.inr_ft_epochs):
        if on_epoch_start is not None:
            on_epoch_start()
        loss_epoch = 0.0
        start = time.time()
        for d1, d2 in batches:
            loss = batch_loss(d1, d2)
            if loss is None:
                continue
            optimizer.zero_grad()
            amp_utils.step(optimizer, loss, scaler)
            loss_epoch += loss.item()

        current_lr = optimizer.param_groups[0]["lr"]
        scheduler.step()
        metrics = {
            "inr_ft_epoch_no": epoch,
            "inr_ft_epoch_time": time.time() - start,
            "inr_ft_avg_loss": loss_epoch / max(num_batches, 1),
            "inr_ft_lr": current_lr,
        }
        print(f"[inr_ft] epoch {epoch}: avg loss {metrics['inr_ft_avg_loss']:.6f}, "
              f"lr {current_lr:.3g}")
        if logging:
            mlflow_log_metrics(mlflow, metrics, step=epoch)
