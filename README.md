# PSIMS: PSF-Aware Single-Subject Multi-View MRI Super-Resolution with Implicit Neural Representations

## Method Overview

![Overview of the three-phase framework](assets/overview_psf.png)

PSIMS reconstructs an isotropic volume of one subject from several anisotropic
(thick-slice) MRI views, using an implicit neural representation (INR):

1. **Phase 1** fits the INR (hash-grid encoder + MLP) to the fixed view.
2. **Phase 2** learns the registration of each moving view.
3. **Phase 3** refines the INR on all views jointly, using the frozen registrations.

Every training phase that fits the INR models the slice-select point spread
function (PSF) of the acquisition (see [PSF forward model](#psf-forward-model)).
Phase 1 and Phase 3 use FreeNeRF-style progressive hash unlock.

![Qualitative comparison of unseen-view brain MRI reconstruction across methods](assets/result-brain.png)

*Qualitative comparison of unseen-view brain MRI reconstruction across methods.*

## Setup

### Prerequisites

- Python 3.10
- NVIDIA GPU with a CUDA 12.4-compatible driver (the Triton hash encoder and the
  phase 2 CUDA graph need an NVIDIA GPU)
- [`uv`](https://docs.astral.sh/uv/)

### Create the environment (.venv)

`pyproject.toml` pins `torch==2.6.0` / `torchvision==0.21.0` from the PyTorch
cu124 index; `uv.lock` holds the resolved training dependencies.

```bash
uv sync                       # creates .venv and installs the package (editable)
source .venv/bin/activate
python -c "import torch; print(torch.__version__, torch.cuda.is_available())"
```

Conda alternative: `conda env create -f environment.yml && conda activate psims && pip install -e . --no-deps`.

### Clone the upstream dependencies

```bash
bash scripts/setup_upstreams.sh
```

This clones [IDIR](https://github.com/MIAGroupUT/IDIR) and
[multi_contrast_inr](https://github.com/jqmcginnis/multi_contrast_inr) into the
repository root.

## PSF forward model

A thick-slice acquisition averages the signal over the slice profile, so each
LR voxel is a weighted average of the underlying isotropic volume along the
slice direction. Training therefore compares `PSF(model(x))` with the acquired
LR intensity, and the INR itself converges to the latent, sharp isotropic volume.

- The PSF is a fixed Gaussian slice profile with FWHM = slice thickness ×
  `FWHM_FACTOR`, applied along each view's own slice axis (taken from its LR
  affine). It is evaluated as a K-tap quadrature: each training coordinate is
  expanded into K offset coordinates in the acquisition frame (before the
  registration warp) and the predictions are averaged with the kernel weights.
- Inference renders the INR directly, without the PSF.
- Config block:

  ```yaml
  PSF:
    ENABLED: true
    FWHM_FACTOR: 1.0          # FWHM relative to the slice thickness
    NUM_TAPS: null            # null -> derived from sigma (+/- 2 sigma)
    SLICE_THICKNESS_MM: null  # null -> slice spacing from the LR affine
  ```

- CLI overrides (phases 1 and 3): `--psf` / `--no-psf` (ablation without the PSF),
  `--psf-num-taps`, `--psf-fwhm-factor`, `--psf-slice-thickness-mm`.
- The batch size of the PSF configs (8000) accounts for the K taps per sample.

### Optional INR fine-tune

`--inr-finetune` continues training the INR of a finished run for a few epochs at
a reduced, cosine-annealed LR, with the PSF fixed and the hash-unlock progress
held at its final value. With `--inr-ft-init-checkpoint` the regular training is
skipped and the INR is loaded from that checkpoint (`*_model.pt` for phase 1,
`*_model_mix.pt` for phase 3). Options: `--inr-ft-epochs` (default 5) and
`--inr-ft-lr-factor` (default 0.1 of the stage-1 peak LR), or the config block
`INR_FINETUNE: {ENABLED, EPOCHS, LR_FACTOR}`. Outputs carry an `_inrft` tag.

## Data

### OASIS-3 (simulated LR views)

Request access to [OASIS-3](https://www.oasis-brains.org/) and arrange the T1w
scans as:

```text
OASIS-3-BIDS-selected/
  selected_participants_brain.tsv
  sub-OAS30433/ses-M066/anat/sub-OAS30433_ses-M066_run-02_T1w.nii.gz
  ...
```

The TSV file drives preprocessing. It is tab-separated (shown as a table here), with a header
row and these two columns:

| participant_id | selected_scan |
|---|---|
| sub-OAS30001_ses-M006_run-01_T1w | sub-OAS30001/ses-M006/anat/sub-OAS30001_ses-M006_run-01_T1w.nii.gz |
| sub-OAS30433_ses-M066_run-02_T1w | sub-OAS30433/ses-M066/anat/sub-OAS30433_ses-M066_run-02_T1w.nii.gz |

- `participant_id`: the subject identifier. It names the output folder
  `<output-root>/<participant_id>/` and is the config's `DATASET.SUBJECT_ID`.
- `selected_scan`: the path to the NIfTI file, relative to the dataset root.

Rows whose scan file is missing are skipped. Then run:

```bash
python scripts/preprocessing_brain_psf.py \
  --dataset-root OASIS-3-BIDS-selected \
  --output-root oasis_random_psf
```

For each subject it simulates 4 mm thick-slice axial, coronal and sagittal views:
the volume is blurred along the slice axis with a Gaussian slice profile
and every 4th slice is kept. The moving views get random rigid motion
(`*_rigid_coronal_LR`, `*_rigid2_sagittal_LR`).

### PI-CAI prostate and abdomen (acquired views)

The `picai_*` and `real_abdomen_*` configs expect per-subject folders with
`<SUBJECT_ID>_axial_LR.nii.gz`, `_coronal_LR.nii.gz` and `_sagittal_LR.nii.gz`
under `SETTINGS.DIRECTORY`.

Set `SETTINGS.DIRECTORY` and `DATASET.SUBJECT_ID` in a config to train on a
different subject.

## Configs

| Config | Data | Fixed view | Moving view (phase 2) | Third view |
|---|---|---|---|---|
| `oasis_fast_rigid_psf.yaml` | OASIS-3 T1w | axial | rigid coronal | rigid sagittal |
| `oasis_fast_rigid_sag_psf.yaml` | OASIS-3 T1w | axial | rigid sagittal | – |
| `picai_fast_psf.yaml` | PI-CAI T2w | axial | coronal | sagittal |
| `picai_fast_sag_psf.yaml` | PI-CAI T2w | axial | sagittal | – |
| `real_abdomen_fast_psf.yaml` | Abdomen T1w | axial | coronal | sagittal |
| `real_abdomen_fast_sag_psf.yaml` | Abdomen T1w | axial | sagittal | – |

The `*_sag_psf.yaml` configs are only used for phase 2 of the third view. All
configs use the fast path:

- `IMAGE_HASH_BACKEND: triton` – fused Triton hash-grid encoding (phases 1 and 3)
- `REGISTRATION_MODEL.STRATEGY: sampled_siren` + `CUDA_GRAPH: true` – sampled
  SIREN registration with an analytic bending energy (phase 2)
- `DEVICE_BATCHING`, `FUSED_ADAMW`, `COMPILE_DECODER`, `AMP` (decoder only), `ALLOW_TF32`

## Typical workflow

Each phase writes to `runs/<unique_id>/` and prints `Output directory: runs/<id>`
at the end; checkpoints are passed to the next phase. In the commands below,
`<phase1_id>`, `<phase2_id>`, `<phase2_view3_id>` and `<phase3_id>` are the
`runs/<id>` folders printed at the end of each phase.

```bash
export MLFLOW_ALLOW_FILE_STORE=true

CFG=configs/oasis_fast_rigid_psf.yaml
CFG_V3=configs/oasis_fast_rigid_sag_psf.yaml

# Phase 1: fixed view
sims-mri-train-phase1 --config $CFG --logging

# Phase 2: view 2
sims-mri-train-phase2 \
  --config $CFG \
  --phase1_checkpoint runs/<phase1_id>/<weight_subdir>/<checkpoint>_model.pt \
  --logging

# Phase 2: view 3, in the same normalized frame as view 2
sims-mri-train-phase2 \
  --config $CFG_V3 \
  --phase1_checkpoint runs/<phase1_id>/<weight_subdir>/<checkpoint>_model.pt \
  --reference_contrast2 rigid_coronal_LR \
  --logging

# Phase 3: two views
sims-mri-train-phase3 \
  --config $CFG \
  --phase1_checkpoint runs/<phase1_id>/<weight_subdir>/<checkpoint>_model.pt \
  --phase2_checkpoint runs/<phase2_id>/<weight_subdir>/<checkpoint>_model_rotation.pt \
  --logging

# Phase 3: three views
sims-mri-train-phase3 \
  --config $CFG \
  --phase1_checkpoint runs/<phase1_id>/<weight_subdir>/<checkpoint>_model.pt \
  --phase2_checkpoint runs/<phase2_id>/<weight_subdir>/<checkpoint>_model_rotation.pt \
  --phase2_checkpoint_view3 runs/<phase2_view3_id>/<weight_subdir>/<checkpoint>_model_rotation.pt \
  --logging

# Optional: INR fine-tune of a finished 1-view (phase 1) run (PSF fixed)
sims-mri-train-phase1 \
  --config $CFG \
  --inr-finetune \
  --inr-ft-init-checkpoint runs/<phase1_id>/<weight_subdir>/<checkpoint>_model.pt \
  --logging

# Optional: INR fine-tune of a finished 2-view run (PSF fixed)
# Use the same phase 1/2 checkpoints as that run. For a 3-view run, add its
# --phase2_checkpoint_view3 and point --inr-ft-init-checkpoint at its _3view checkpoint.
sims-mri-train-phase3 \
  --config $CFG \
  --phase1_checkpoint runs/<phase1_id>/<weight_subdir>/<checkpoint>_model.pt \
  --phase2_checkpoint runs/<phase2_id>/<weight_subdir>/<checkpoint>_model_rotation.pt \
  --inr-finetune \
  --inr-ft-init-checkpoint runs/<phase3_id>/<weight_subdir>/<checkpoint>_model_mix.pt \
  --logging
```

`--reference_contrast2` is the `LR_CONTRAST2` of the main config (`coronal_LR` for
PI-CAI and abdomen). Phase 3 checks that the third view shares the primary
normalization and stops otherwise.

Outputs (under `runs/<id>/hash_*_img*/`): phase 1 writes `*_ct1_init.nii.gz` (the phase 1 INR rendered on the fixed view's own voxel grid) and
the isotropic `*_iso.nii.gz`; phase 3 writes the isotropic `*_mixed.nii.gz` and
each view's frame (`*_ct1_mixed`, `*_ct2_mixed`, `*_ct3_mixed`). Runs are also
logged to `runs/experiment_log_*.csv` and, with `--logging`, to MLflow (`./mlruns`).

The modules can also be run directly, e.g.
`python -m sims_mri.training.phase2_registration --help`.
