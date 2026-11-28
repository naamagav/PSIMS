import math
import numpy as np


def inverse_min_max_scale(X, x_min, x_max, s_min=-1.0, s_max=1.0):
    """Invert min_max_scale: map from [s_min, s_max] back to [x_min, x_max]."""
    return (X - s_min) / (s_max - s_min) * (x_max - x_min) + x_min


# Robust percentile window for saved outputs (full-FOV volumes are mostly air).
OUTPUT_PMIN = 1.0
OUTPUT_PMAX = 99.9

# Header tag of volumes scaled by percentile_scale_01.
PNORM_DESCRIP = "sims pnorm p1-p99.9"


def percentile_scale_01(arr, pmin=OUTPUT_PMIN, pmax=OUTPUT_PMAX):
    """Map the [pmin, pmax] percentile window of `arr` to [0, 1] and clip."""
    arr = np.asarray(arr, dtype=np.float32)
    lo, hi = np.percentile(arr, [pmin, pmax])
    if not (np.isfinite(lo) and np.isfinite(hi)) or hi <= lo:
        # Near-constant volume: fall back to the full range.
        lo, hi = float(np.min(arr)), float(np.max(arr))
        if hi <= lo:
            return np.zeros_like(arr, dtype=np.float32)
    out = (arr - lo) / (hi - lo)
    return np.clip(out, 0.0, 1.0).astype(np.float32)


def rescale_for_nifti(raw_output, skull_stripped, intensity_min=None, intensity_max=None,
                      pmin=OUTPUT_PMIN, pmax=OUTPUT_PMAX):
    """Rescale model output for NIfTI saving.

    Skull-stripped data: inverse normalization, negatives clipped to zero.
    Otherwise: percentile window [pmin, pmax] mapped to [0, 1] (percentile_scale_01).
    """
    arr = raw_output.reshape(-1, 1)
    if skull_stripped:
        result = inverse_min_max_scale(arr, intensity_min, intensity_max)
        return np.clip(result, 0.0, None)
    else:
        return percentile_scale_01(arr, pmin=pmin, pmax=pmax)


def output_nifti(data, affine, skull_stripped=False):
    """float32 NIfTI image for a volume returned by rescale_for_nifti."""
    import nibabel as nib

    img = nib.Nifti1Image(np.asarray(data, dtype=np.float32), affine)
    img.set_data_dtype(np.float32)
    if not skull_stripped:
        img.header["descrip"] = PNORM_DESCRIP.encode()
    return img


def get_rotation_matrix_numpy(theta_rot_x, theta_rot_y, theta_rot_z):
    x_rot_mat = np.array([[1, 0, 0, 0],
                       [0, np.cos(theta_rot_x), -np.sin(theta_rot_x), 0],
                       [0, np.sin(theta_rot_x), np.cos(theta_rot_x), 0],
                       [0, 0, 0, 1]])

    y_rot_mat = np.array([[np.cos(theta_rot_y), 0, np.sin(theta_rot_y), 0],
                       [0, 1, 0, 0],
                       [-np.sin(theta_rot_y), 0, np.cos(theta_rot_y), 0],
                       [0, 0, 0, 1]])

    z_rot_mat = np.array([[np.cos(theta_rot_z), -np.sin(theta_rot_z), 0, 0],
                       [np.sin(theta_rot_z), np.cos(theta_rot_z), 0, 0],
                       [0, 0, 1, 0],
                       [0, 0, 0, 1]])

    return x_rot_mat.dot(y_rot_mat).dot(z_rot_mat)


class EarlyStopping:
    """Early stopping to stop training when loss doesn't improve after patience epochs."""

    def __init__(self, patience=10, delta_fraction=0.0001, mode='min', verbose=False):
        """
        Args:
            patience (int): How long to wait after last time loss improved.
            delta_fraction (float): Relative improvement threshold applied to best_loss.
            mode (str): One of 'min' or 'max'. In 'min' mode, training will stop when the
                        monitored quantity stops decreasing.
            verbose (bool): If True, prints a message for each improvement.
        """
        self.patience = patience
        self.delta_fraction = delta_fraction
        self.mode = mode
        self.verbose = verbose
        self.counter = 0
        self.early_stop = False
        self.best_loss = None
        self.improved = False  # True if last __call__ resulted in an improvement
        self.best_epoch = None  # Epoch number when best_loss was recorded
        self._current_epoch = -1  # Internal counter for epoch tracking

    def __call__(self, current_loss):
        """Return True when the early stopping criterion is met."""
        self._current_epoch += 1
        self.improved = False  # Reset for this call

        # A non-finite loss is a bug upstream (e.g. a loss over an empty batch).
        if not math.isfinite(current_loss):
            raise ValueError(
                f"EarlyStopping received a non-finite loss ({current_loss}) at "
                f"epoch {self._current_epoch}. This indicates a bug in the "
                f"training loop rather than a diverged model -- check for a loss "
                f"term reduced over an empty batch."
            )

        if self.best_loss is None:
            self.best_loss = current_loss
            self.best_epoch = self._current_epoch
            self.improved = True  # First call is always an "improvement"
        else:
            # Check if current loss is better than best loss
            if self.mode == 'min':
                # For minimization: improvement means current < best - delta
                is_improvement = current_loss < self.best_loss - self.best_loss * self.delta_fraction
            else:
                # For maximization: improvement means current > best + delta
                is_improvement = current_loss > self.best_loss + self.best_loss * self.delta_fraction

            if is_improvement:
                self.best_loss = current_loss
                self.best_epoch = self._current_epoch
                self.improved = True
                self.counter = 0
            else:
                self.counter += 1
                if self.verbose:
                    print(f'EarlyStopping counter: {self.counter} out of {self.patience}')
                if self.counter >= self.patience:
                    self.early_stop = True

        return self.early_stop

    def reset(self):
        """Reset the early stopping counter and best loss."""
        self.counter = 0
        self.early_stop = False
        self.best_loss = None
        self.improved = False
        self.best_epoch = None
        self._current_epoch = -1
