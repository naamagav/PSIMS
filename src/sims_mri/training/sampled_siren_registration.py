"""Sampled SIREN registration against a frozen Phase-1 field (STRATEGY: sampled_siren).

Image and bending terms are evaluated on sampled LR points; bending uses the
nominal training batch size as denominator.
"""

import json
import math
import time
from dataclasses import dataclass

import torch

from sims_mri.acceleration.siren_bending import (
    compute_bending_energy_for_siren_terms6,
)
from sims_mri.acceleration.siren_spec import extract_siren_spec


class SignedEarlyStopping:
    """Track the true minimum separately from sign-safe patience improvement."""

    def __init__(self, patience, min_delta=1e-5, relative_delta=1e-4):
        if patience < 1 or min_delta < 0 or relative_delta < 0:
            raise ValueError("Invalid registration stopping configuration")
        self.patience = patience
        self.min_delta = min_delta
        self.relative_delta = relative_delta
        self.best_loss = None
        self.anchor_loss = None
        self.counter = 0
        self.improved = False

    def __call__(self, loss):
        if not math.isfinite(loss):
            raise ValueError(f"Registration validation loss is not finite: {loss}")
        self.improved = self.best_loss is None or loss < self.best_loss
        if self.improved:
            self.best_loss = loss
        threshold = (
            max(self.min_delta, abs(self.anchor_loss) * self.relative_delta)
            if self.anchor_loss is not None
            else 0.0
        )
        if self.anchor_loss is None or loss < self.anchor_loss - threshold:
            self.anchor_loss = loss
            self.counter = 0
        else:
            self.counter += 1
        return self.counter >= self.patience


@dataclass(frozen=True)
class SampledSirenOptions:
    epochs: int
    learning_rate: float
    seed: int
    nominal_batch_size: int
    alpha: float
    steps_per_epoch: int = 16
    points_per_step: int = 4096
    regularization_points: int = 512
    validation_points: int = 16384
    patience: int = 5
    min_delta: float = 1e-5
    relative_delta: float = 1e-4
    early_stopping: bool = True
    clamp_coords: bool = False
    refinement_epochs: int = 0
    refinement_lr_factor: float = 0.1


@dataclass(frozen=True)
class SampledSirenResult:
    best_epoch: int
    initial_loss: float
    initial_image_loss: float
    initial_bending_loss: float
    best_loss: float
    best_image_loss: float
    best_bending_loss: float
    final_loss: float
    final_image_loss: float
    final_bending_loss: float
    last_epoch_loss: float
    epochs_run: int
    steps_run: int
    bending_steps: int
    training_points: int
    validation_points: int
    validation_bending_points: int
    initial_stage_epochs: int
    initial_stage_steps: int
    refinement_epochs_run: int
    refinement_steps_run: int
    initial_stage_end: str
    best_stage: str
    stage_learning_rates: dict


def initialize_siren_identity(registration):
    """Zero only the final affine layer, and only when this strategy is called."""
    spec = extract_siren_spec(registration)
    if spec.source != "IDIR.networks.networks.Siren":
        raise ValueError("sampled_siren requires the IDIR SIREN displacement architecture")
    with torch.no_grad():
        spec.layers[-1].linear.weight.zero_()
        spec.layers[-1].linear.bias.zero_()


def train_sampled_siren_registration(
    registration,
    input_mapper,
    image_model,
    moving_coords,
    moving_labels,
    criterion,
    loss_name,
    options,
    log_metrics=None,
    cuda_graph=False,
):
    """Fit, then restore the best validation state (identity included).

    Validation uses fixed held-out LR observations.
    """
    limits = (
        options.epochs,
        options.steps_per_epoch,
        options.points_per_step,
        options.regularization_points,
        options.validation_points,
        options.nominal_batch_size,
    )
    if any(not isinstance(value, int) or value < 1 for value in limits):
        raise ValueError(
            "Sampled SIREN requires positive integer counts and a nominal bending denominator"
        )
    if options.points_per_step < 2 or options.validation_points < 2:
        raise ValueError("Sampled SIREN correlation requires at least two image/validation points")
    if any(
        not math.isfinite(value) or value <= 0 for value in (options.learning_rate, options.alpha)
    ):
        raise ValueError("Sampled SIREN requires finite positive LR and active bending alpha")
    if (
        not isinstance(options.refinement_epochs, int)
        or isinstance(options.refinement_epochs, bool)
        or not 0 <= options.refinement_epochs <= 20
    ):
        raise ValueError("Sampled SIREN refinement_epochs must be an integer from 0 through 20")
    if not math.isfinite(options.refinement_lr_factor) or not 0 < options.refinement_lr_factor < 1:
        raise ValueError(
            "Sampled SIREN refinement_lr_factor must be finite and between zero and one"
        )
    if moving_coords.ndim != 2 or moving_coords.shape[1] != 3:
        raise ValueError("Moving LR coordinates must have shape [N, 3]")
    if moving_labels.shape != (len(moving_coords), 1) or len(moving_coords) < 4:
        raise ValueError(
            "Sampled SIREN requires at least four paired LR observations shaped [N, 1]"
        )
    if loss_name not in ("cc", "mi", "nmi", "mse", "l1"):
        raise ValueError(f"Unsupported registration image loss: {loss_name}")
    if not isinstance(cuda_graph, bool):
        raise ValueError("Sampled SIREN cuda_graph must be boolean")
    if cuda_graph and (moving_coords.device.type != "cuda" or torch.version.hip is not None):
        raise ValueError("Sampled SIREN cuda_graph requires NVIDIA CUDA; no CPU fallback")
    if cuda_graph and loss_name not in ("cc", "mse", "l1"):
        raise ValueError("Sampled SIREN cuda_graph supports only cc, mse and l1")
    stopping = SignedEarlyStopping(options.patience, options.min_delta, options.relative_delta)

    # Separate generators, no global RNG changes.
    device = moving_coords.device
    split_rng = torch.Generator(device=device).manual_seed(options.seed)
    image_rng = torch.Generator(device=device).manual_seed(options.seed + 1)
    bending_rng = torch.Generator(device=device).manual_seed(options.seed + 2)
    validation_rng = torch.Generator(device=device).manual_seed(options.seed + 3)
    order = torch.randperm(len(moving_coords), generator=split_rng, device=device)
    validation_n = max(2, min(options.validation_points, len(moving_coords) // 4))
    valid_ids, train_ids = order[:validation_n], order[validation_n:]
    train_coords, train_labels = moving_coords[train_ids], moving_labels[train_ids]
    valid_coords, valid_labels = moving_coords[valid_ids], moving_labels[valid_ids]
    probe_ids = torch.randperm(validation_n, generator=validation_rng, device=device)
    valid_bending_coords = valid_coords[probe_ids[: options.regularization_points]]

    for frozen in (input_mapper, image_model):
        frozen.eval().requires_grad_(False)
        for parameter in frozen.parameters():
            parameter.grad = None
    registration.train()
    initialize_siren_identity(registration)
    graph_runner = None
    scalar_constants = None
    if cuda_graph:
        from sims_mri.training.phase2_cuda_graph import (
            Phase2CudaGraph,
            prepare_graph_constants,
        )

        torch.cuda.synchronize(device)
        graph_setup_started = time.perf_counter()
        scalar_constants = prepare_graph_constants(registration, input_mapper, moving_coords)

    def image_loss(coords, labels):
        transformed = coords + registration(coords)
        if options.clamp_coords:
            transformed = transformed.clamp(-1.0, 1.0)
        predicted = image_model(input_mapper(transformed))
        if loss_name == "cc":
            return criterion(predicted, labels)
        if loss_name in ("mi", "nmi"):
            return 1 - criterion(predicted.T[None, :], labels.T[None, :])
        return criterion(predicted.T[None, :], labels.T[None, :])

    def bending_loss(coords):
        # The helper already averages over points; the denominator is the nominal batch size.
        if scalar_constants is None:
            return compute_bending_energy_for_siren_terms6(
                registration, coords, options.nominal_batch_size
            )
        return compute_bending_energy_for_siren_terms6(
            registration, coords, options.nominal_batch_size, scalar_constants=scalar_constants
        )

    if cuda_graph:
        # Deterministic warmup inputs do not consume any sampling generator.
        warm_image_ids = torch.arange(options.points_per_step, device=device) % len(train_coords)
        warm_bending_ids = torch.arange(options.regularization_points, device=device) % len(
            train_coords
        )
        graph_runner = Phase2CudaGraph(
            registration,
            input_mapper,
            image_model,
            image_loss,
            bending_loss,
            (
                train_coords[warm_image_ids],
                train_labels[warm_image_ids],
                train_coords[warm_bending_ids],
            ),
            options.alpha,
        )
        torch.cuda.synchronize(device)
        graph_runner.setup_seconds = time.perf_counter() - graph_setup_started

    def snapshot():
        return {
            key: value.detach().cpu().clone() for key, value in registration.state_dict().items()
        }

    def validation():
        # terms6 needs no backward graph, so validation runs under no_grad.
        with torch.no_grad():
            agreement = image_loss(valid_coords, valid_labels).item()
            bending = bending_loss(valid_bending_coords).item()
        return agreement + options.alpha * bending, agreement, bending

    initial_score, initial_image, initial_bending = validation()
    best_image, best_bending = initial_image, initial_bending
    stopping(initial_score)
    best_state, best_epoch = snapshot(), 0
    steps_run = epoch = 0
    stage_epochs = {"initial": 0, "refinement": 0}
    stage_learning_rates = {"initial": options.learning_rate}
    initial_stage_end, best_stage = "epoch_cap", "identity"
    stages = [("initial", options.epochs, options.learning_rate)]
    if options.refinement_epochs:
        stages.append(
            (
                "refinement",
                options.refinement_epochs,
                options.learning_rate * options.refinement_lr_factor,
            )
        )
    for stage_index, (stage, stage_limit, learning_rate) in enumerate(stages):
        if stage == "refinement":
            # Restart from the best state with fresh Adam moments.
            registration.load_state_dict(best_state)
            best_loss = stopping.best_loss
            stopping = SignedEarlyStopping(
                options.patience, options.min_delta, options.relative_delta
            )
            stopping(best_loss)
            stage_learning_rates[stage] = learning_rate
            print(f"Sampled SIREN refinement: restored epoch {best_epoch}, lr={learning_rate:g}")
        optimizer = torch.optim.Adam(registration.parameters(), lr=learning_rate)
        for stage_epoch in range(1, stage_limit + 1):
            epoch += 1
            stage_epochs[stage] += 1
            start = time.perf_counter()
            image_losses, bending_losses = [], []
            for _ in range(options.steps_per_epoch):
                image_ids = torch.randint(
                    len(train_coords),
                    (options.points_per_step,),
                    generator=image_rng,
                    device=device,
                )
                bending_ids = torch.randint(
                    len(train_coords),
                    (options.regularization_points,),
                    generator=bending_rng,
                    device=device,
                )
                optimizer.zero_grad(set_to_none=True)
                if graph_runner is None:
                    agreement = image_loss(train_coords[image_ids], train_labels[image_ids])
                    bending = bending_loss(train_coords[bending_ids])
                    total = agreement + options.alpha * bending
                    total.backward()
                else:
                    agreement, bending, total = graph_runner.replay(
                        train_coords[image_ids], train_labels[image_ids], train_coords[bending_ids]
                    )
                optimizer.step()
                image_losses.append(agreement.detach())
                bending_losses.append(bending.detach())
                steps_run += 1
            score, val_image, val_bending = validation()
            should_stop = stopping(score)
            if stopping.improved:
                best_state, best_epoch = snapshot(), epoch
                best_image, best_bending = val_image, val_bending
                best_stage = stage
            train_image = torch.stack(image_losses).mean().item()
            train_bending = torch.stack(bending_losses).mean().item()
            metrics = {
                "reg_epoch_no": epoch,
                "reg_avg_loss": train_image + options.alpha * train_bending,
                "reg_image_loss": train_image,
                "reg_bending_loss": train_bending,
                "reg_val_loss": score,
                "reg_val_image_loss": val_image,
                "reg_val_bending_loss": val_bending,
                "reg_best_loss": stopping.best_loss,
                "reg_epoch_time": time.perf_counter() - start,
                "reg_steps": steps_run,
                "reg_lr": learning_rate,
                "reg_stage_index": stage_index,
                "reg_stage_epoch": stage_epoch,
            }
            print(
                f"Sampled SIREN epoch {epoch}/{options.epochs + options.refinement_epochs}: validation={score:.7f}, "
                f"image={val_image:.7f}, bending={val_bending:.7g}, steps={steps_run}"
            )
            if log_metrics is not None:
                log_metrics(metrics, epoch)
            if options.early_stopping and should_stop:
                if stage == "initial":
                    initial_stage_end = "patience"
                break
    registration.load_state_dict(best_state)
    final_score, final_image, final_bending = validation()
    if graph_runner is not None:
        print("PHASE2_CUDA_GRAPH_RESULT " + json.dumps(graph_runner.receipt(), sort_keys=True))
    return SampledSirenResult(
        best_epoch,
        initial_score,
        initial_image,
        initial_bending,
        stopping.best_loss,
        best_image,
        best_bending,
        final_score,
        final_image,
        final_bending,
        score,
        epoch,
        steps_run,
        steps_run,
        len(train_coords),
        validation_n,
        len(valid_bending_coords),
        stage_epochs["initial"],
        stage_epochs["initial"] * options.steps_per_epoch,
        stage_epochs["refinement"],
        stage_epochs["refinement"] * options.steps_per_epoch,
        initial_stage_end,
        best_stage,
        stage_learning_rates,
    )
