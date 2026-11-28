"""Simulate thick-slice LR views from OASIS-3 T1w scans (slice PSF + decimation)."""

import argparse
import json
import shutil
from pathlib import Path
import hashlib

import nibabel as nib
import nibabel.processing as nip
import numpy as np
import pandas as pd
from scipy.ndimage import gaussian_filter1d

from sims_mri.psf import slice_psf_sigma_mm
from sims_mri.utils import get_rotation_matrix_numpy

RESAMPLING_FACTORS = {
    "axial": (1, 1, 4),
    "coronal": (1, 4, 1),
    "sagittal": (4, 1, 1),
}

# Slice-select (through-plane) array axis of each view; must match RESAMPLING_FACTORS.
VIEW_AXIS = {
    "axial": 2,
    "coronal": 1,
    "sagittal": 0,
}


def stable_seed(subject_id: str) -> int:
    digest = hashlib.sha256(subject_id.encode("utf-8")).digest()
    return int.from_bytes(digest[:4], "big") % (2**31)


def _skip(path, skip_existing):
    """Return True (and print a message) if `path` already exists and should
    not be recreated."""
    if skip_existing and Path(path).exists():
        print(f"[*] Skipping existing file: {path}")
        return True
    return False


def slice_psf_sigma_vox(voxel_size_mm, downsample_factor, fwhm_factor=1.0):
    """Gaussian sigma (voxels) of a slice profile whose FWHM is the slice
    thickness times `fwhm_factor`. Shares sims_mri.psf with the training model."""
    slice_thickness_mm = voxel_size_mm * downsample_factor
    sigma_mm = slice_psf_sigma_mm(slice_thickness_mm, fwhm_factor)
    sigma_vox = sigma_mm / voxel_size_mm
    return sigma_vox


def apply_slice_psf(data, axis, voxel_size_mm, downsample_factor, fwhm_factor=1.0):
    """Blur `data` along `axis` only (in-plane axes untouched)."""
    sigma_vox = slice_psf_sigma_vox(voxel_size_mm, downsample_factor, fwhm_factor)
    if sigma_vox <= 0:
        return data
    blurred = gaussian_filter1d(
        data.astype(np.float64), sigma=sigma_vox, axis=axis, mode="nearest"
    )
    return blurred


def decimate_axis(img, axis, factor):
    """Keep every `factor`-th slice along `axis` (index picking, no interpolation),
    so the in-plane axes stay identical to the input."""
    factor_int = max(int(round(factor)), 1)
    data = np.asanyarray(img.dataobj)
    n = data.shape[axis]

    # Take the centre slice of each `factor`-wide block.
    start = factor_int // 2
    indices = np.arange(start, n, factor_int)

    slicer = [slice(None)] * 3
    slicer[axis] = indices
    new_data = data[tuple(slicer)]

    # Update spacing/origin along `axis` only.
    new_affine = img.affine.copy()
    axis_vec = img.affine[:, axis].copy()
    new_affine[:, 3] += axis_vec * start  # shift origin to first sampled slice
    new_affine[:, axis] = axis_vec * factor_int  # new spacing along this axis

    new_img = nib.Nifti1Image(new_data, affine=new_affine, header=img.header)
    new_img.header.set_data_dtype(new_data.dtype)
    return new_img


def resample_nib(img, voxel_spacing=(1, 1, 1), order=3):
    """Resample a NIfTI image to the given voxel spacing."""
    aff = img.affine
    shp = img.shape
    zms = img.header.get_zooms()
    new_shp = tuple(
        np.rint(
            [
                shp[0] * zms[0] / voxel_spacing[0],
                shp[1] * zms[1] / voxel_spacing[1],
                shp[2] * zms[2] / voxel_spacing[2],
            ]
        ).astype(int)
    )
    new_aff = nib.affines.rescale_affine(aff, shp, voxel_spacing, new_shp)
    new_img = nip.resample_from_to(img, (new_shp, new_aff), order=order, cval=0)
    print("[*] Image resampled to voxel size:", voxel_spacing)
    return new_img


def resample_and_save(
    input_file,
    output_file,
    view,
    apply_psf=True,
    psf_fwhm_factor=1.0,
    skip_existing=True,
):
    """Blur the through-plane axis of `view` with the slice PSF, then decimate it.

    apply_psf: Gaussian blur (FWHM = slice thickness * psf_fwhm_factor) before decimating.
    skip_existing: keep `output_file` if it already exists.
    """
    if _skip(output_file, skip_existing):
        return

    img = nib.load(input_file)
    voxel_spacing = RESAMPLING_FACTORS.get(view.lower())
    if voxel_spacing is None:
        print(f"Invalid view: {view}. Use axial, sagittal, or coronal.")
        return

    axis = VIEW_AXIS[view.lower()]
    orig_zooms = img.header.get_zooms()[:3]
    voxel_size_mm = float(orig_zooms[axis])
    downsample_factor = float(voxel_spacing[axis]) / voxel_size_mm

    if downsample_factor <= 1.0 + 1e-6:
        # Nothing to downsample: save unchanged so the output set is complete.
        nib.save(img, output_file)
        print(f"[*] No downsampling needed for view={view}; saved as-is to {output_file}")
        return

    data = np.asanyarray(img.dataobj)
    orig_dtype = data.dtype

    if apply_psf:
        data = apply_slice_psf(
            data,
            axis=axis,
            voxel_size_mm=voxel_size_mm,
            downsample_factor=downsample_factor,
            fwhm_factor=psf_fwhm_factor,
        )
        print(
            f"[*] Applied slice-select PSF along axis {axis} "
            f"(view={view}, downsample_factor={downsample_factor:.2f}, "
            f"sigma={slice_psf_sigma_vox(voxel_size_mm, downsample_factor, psf_fwhm_factor):.3f} vox)"
        )
        if np.issubdtype(orig_dtype, np.integer):
            data = data.astype(np.float32)

    img = nib.Nifti1Image(data, affine=img.affine, header=img.header)
    img.header.set_data_dtype(data.dtype)
    new_img = decimate_axis(img, axis=axis, factor=downsample_factor)
    nib.save(new_img, output_file)

    print(
        f"[*] Slice-axis decimated (view={view}, factor={round(downsample_factor)}); "
        f"in-plane axes left untouched. Saved as {output_file}"
    )


def preprocess_oasis_subject(
    input_fname,
    subject_id,
    output_root=Path("oasis_random"),
    apply_psf=True,
    psf_fwhm_factor=1.0,
    skip_existing=True,
):
    subject_output_dir = output_root / subject_id
    subject_output_dir.mkdir(parents=True, exist_ok=True)
    fname = Path(input_fname).name
    output_base = subject_output_dir / fname
    print(f"[*] Preprocessing {fname}")

    if _skip(output_base, skip_existing):
        pass
    else:
        shutil.copyfile(input_fname, output_base)

    # Axial, coronal, and sagittal LR views (plain, no rigid/affine transform)
    for view in ["axial", "coronal", "sagittal"]:
        output_fname = str(output_base).replace(".nii.gz", f"_{view}_LR.nii.gz")
        resample_and_save(
            input_file=str(output_base),
            output_file=output_fname,
            view=view,
            apply_psf=apply_psf,
            psf_fwhm_factor=psf_fwhm_factor,
            skip_existing=skip_existing,
        )

    # Padded baseline (for CNN based baseline)
    padded_target_shape = (256, 256, 256)
    padded_fname = str(output_base).replace(".nii.gz", "_padded.nii.gz")

    if _skip(padded_fname, skip_existing):
        pass
    else:
        img = nib.load(output_base)
        data = np.asanyarray(img.dataobj)
        affine = img.affine
        padded = np.zeros(padded_target_shape, dtype=data.dtype)
        src_shape = data.shape

        slices = []
        for axis in range(3):
            target_dim = padded_target_shape[axis]
            src_dim = src_shape[axis]
            if src_dim > target_dim:
                raise ValueError(
                    f"Source dimension {src_dim} exceeds target {target_dim} along axis {axis} "
                    f"for volume {fname}"
                )
            pad_before = (target_dim - src_dim) // 2
            pad_after = target_dim - src_dim - pad_before
            slices.append(slice(pad_before, target_dim - pad_after))

        padded[tuple(slices)] = data
        nib.save(nib.Nifti1Image(padded, affine=affine), padded_fname)

    for view in ["axial", "sagittal", "coronal"]:
        output_fname = padded_fname.replace(".nii.gz", f"_{view}_LR.nii.gz")
        resample_and_save(
            input_file=padded_fname,
            output_file=output_fname,
            view=view,
            apply_psf=apply_psf,
            psf_fwhm_factor=psf_fwhm_factor,
            skip_existing=skip_existing,
        )

    # Random rigid transforms (seeded per subject) for the moving views
    img = nib.load(output_base)
    rng = np.random.RandomState(stable_seed(subject_id))
    base = str(output_base)


    # Translation (affine shift)
    translate_vec = np.append(rng.uniform(-8, 8, size=3), 0)
    print(f"[*] Random translation for {subject_id}: {translate_vec[:3]} mm")
    translated_fname = base.replace(".nii.gz", "_translated.nii.gz")
    if not _skip(translated_fname, skip_existing):
        new_affine = img.affine.copy()
        new_affine[:, -1] += translate_vec
        nib.save(
            nib.Nifti1Image(np.asanyarray(img.dataobj), affine=new_affine),
            translated_fname,
        )

    # Second independent translation (affine shift), paired with rotation2/rigid2.
    translate_vec_sag = np.append(rng.uniform(-8, 8, size=3), 0)
    print(f"[*] Random translation (translated2/rigid2) for {subject_id}: {translate_vec_sag[:3]} mm")
    translated2_fname = base.replace(".nii.gz", "_translated2.nii.gz")
    if not _skip(translated2_fname, skip_existing):
        new_affine_sag = img.affine.copy()
        new_affine_sag[:, -1] += translate_vec_sag
        nib.save(
            nib.Nifti1Image(np.asanyarray(img.dataobj), affine=new_affine_sag),
            translated2_fname,
        )

    # Rotation only
    theta_x = rng.uniform(-0.1, 0.1)
    print(f"[*] Random x-axis rotation for {subject_id}: {theta_x:.6f} rad")
    rotation_mat = get_rotation_matrix_numpy(theta_x, 0.0, 0.0)
    rotated_fname = base.replace(".nii.gz", "_rotated.nii.gz")
    if not _skip(rotated_fname, skip_existing):
        rotated_affine = img.affine.copy().dot(rotation_mat)
        nib.save(
            nib.Nifti1Image(np.asanyarray(img.dataobj), affine=rotated_affine),
            rotated_fname,
        )

    # Rigid (rotation + translation)
    rigid_fname = base.replace(".nii.gz", "_rigid.nii.gz")
    if not _skip(rigid_fname, skip_existing):
        rigid_affine = img.affine.copy().dot(rotation_mat)
        rigid_affine[:, -1] += translate_vec
        nib.save(
            nib.Nifti1Image(np.asanyarray(img.dataobj), affine=rigid_affine),
            rigid_fname,
        )

    # Second independent rotation (rotated2), paired with translated2/rigid2, for the sagittal view.
    theta_y = rng.uniform(-0.1, 0.1)
    print(f"[*] Random y-axis rotation (rotated2/rigid2) for {subject_id}: {theta_y:.6f} rad")
    rotation_mat_sag = get_rotation_matrix_numpy(0.0, theta_y, 0.0)
    rotated2_fname = base.replace(".nii.gz", "_rotated2.nii.gz")
    if not _skip(rotated2_fname, skip_existing):
        rotated_affine_sag = img.affine.copy().dot(rotation_mat_sag)
        nib.save(
            nib.Nifti1Image(np.asanyarray(img.dataobj), affine=rotated_affine_sag),
            rotated2_fname,
        )

    # Second independent rigid transform (rotation2 + translation2), for the sagittal view.
    rigid2_fname = base.replace(".nii.gz", "_rigid2.nii.gz")
    if not _skip(rigid2_fname, skip_existing):
        rigid_affine_sag = img.affine.copy().dot(rotation_mat_sag)
        rigid_affine_sag[:, -1] += translate_vec_sag
        nib.save(
            nib.Nifti1Image(np.asanyarray(img.dataobj), affine=rigid_affine_sag),
            rigid2_fname,
        )

    # Record the random transform parameters.
    transforms_fname = base.replace(".nii.gz", "_transforms.json")
    if not _skip(transforms_fname, skip_existing):
        transform_params = {
            "subject_id": subject_id,
            "translated": {
                "translation_mm": translate_vec[:3].tolist(),
            },
            "translated2": {
                "translation_mm": translate_vec_sag[:3].tolist(),
            },
            "rotated": {
                "theta_x_rad": float(theta_x),
            },
            "rotated2": {
                "theta_y_rad": float(theta_y),
            },
            "rigid": {
                "theta_x_rad": float(theta_x),
                "translation_mm": translate_vec[:3].tolist(),
            },
            "rigid2": {
                "theta_y_rad": float(theta_y),
                "translation_mm": translate_vec_sag[:3].tolist(),
            },
        }
        with open(transforms_fname, "w") as f:
            json.dump(transform_params, f, indent=2)
        print(f"[*] Saved transform parameters to {transforms_fname}")

    # Coronal LR views for each (first-pair) transform variant
    for suffix in ["_translated", "_rotated", "_rigid"]:
        variant_fname = base.replace(".nii.gz", f"{suffix}.nii.gz")
        output_fname = variant_fname.replace(".nii.gz", "_coronal_LR.nii.gz")
        resample_and_save(
            input_file=variant_fname,
            output_file=output_fname,
            view="coronal",
            apply_psf=apply_psf,
            psf_fwhm_factor=psf_fwhm_factor,
            skip_existing=skip_existing,
        )

    # Sagittal LR views for each (second-pair) transform variant
    for suffix in ["_translated2", "_rotated2", "_rigid2"]:
        variant_fname = base.replace(".nii.gz", f"{suffix}.nii.gz")
        output_fname = variant_fname.replace(".nii.gz", "_sagittal_LR.nii.gz")
        resample_and_save(
            input_file=variant_fname,
            output_file=output_fname,
            view="sagittal",
            apply_psf=apply_psf,
            psf_fwhm_factor=psf_fwhm_factor,
            skip_existing=skip_existing,
        )

    # Mean baseline from axial + coronal LR resampled
    axial_fname = base.replace(".nii.gz", "_axial_LR.nii.gz")
    coronal_fname = base.replace(".nii.gz", "_coronal_LR.nii.gz")
    axial_resampled_fname = axial_fname.replace("_LR.nii.gz", "_LR_resampled.nii.gz")
    coronal_resampled_fname = coronal_fname.replace("_LR.nii.gz", "_LR_resampled.nii.gz")
    mean_fname = base.replace(".nii.gz", "_axial_LR_coronal_LR_mean.nii.gz")

    if skip_existing and Path(axial_resampled_fname).exists():
        print(f"[*] Skipping existing file: {axial_resampled_fname}")
        axial_img = nib.load(axial_resampled_fname)
    else:
        axial_img = resample_nib(nib.load(axial_fname), voxel_spacing=(1, 1, 1))
        nib.save(axial_img, axial_resampled_fname)

    if skip_existing and Path(coronal_resampled_fname).exists():
        print(f"[*] Skipping existing file: {coronal_resampled_fname}")
        coronal_img = nib.load(coronal_resampled_fname)
    else:
        coronal_img = resample_nib(nib.load(coronal_fname), voxel_spacing=(1, 1, 1))
        nib.save(coronal_img, coronal_resampled_fname)

    if not _skip(mean_fname, skip_existing):
        mean_img = nib.Nifti1Image(
            (axial_img.dataobj + coronal_img.dataobj) / 2, axial_img.affine, axial_img.header
        )
        nib.save(mean_img, mean_fname)


def main():
    parser = argparse.ArgumentParser(
        description="Preprocess OASIS-3 brain MRI scans for PSIMS training."
    )
    parser.add_argument(
        "--dataset-root",
        type=Path,
        default=Path("OASIS-3-BIDS-selected"),
        help="Root directory of the OASIS-3 BIDS dataset (default: OASIS-3-BIDS-selected)",
    )
    parser.add_argument(
        "--output-root",
        type=Path,
        default=Path("oasis_random"),
        help="Output directory for preprocessed subjects (default: oasis_random)",
    )
    parser.add_argument(
        "--no-psf",
        action="store_true",
        help="Disable slice-select PSF blurring before downsampling (legacy behavior).",
    )
    parser.add_argument(
        "--psf-fwhm-factor",
        type=float,
        default=1.0,
        help="Scale factor on the PSF FWHM relative to the nominal slice thickness (default: 1.0).",
    )
    parser.add_argument(
        "--overwrite",
        action="store_true",
        help="Recreate output files even if they already exist (default: skip existing files).",
    )
    args = parser.parse_args()
    apply_psf = not args.no_psf
    psf_fwhm_factor = args.psf_fwhm_factor
    skip_existing = not args.overwrite

    participants_file = args.dataset_root / "selected_participants_brain.tsv"
    participants_df = pd.read_csv(participants_file, sep="\t")
    required_columns = {"participant_id", "selected_scan"}
    missing_columns = required_columns.difference(participants_df.columns)
    if missing_columns:
        raise ValueError(f"Missing required columns in TSV: {missing_columns}")

    records = []
    for row in participants_df.itertuples(index=False):
        subject_id = row.participant_id
        rel_scan_path = Path(row.selected_scan)
        full_scan_path = args.dataset_root / rel_scan_path
        if not full_scan_path.exists():
            print(f"[!] Skipping {subject_id}: selected scan not found -> {rel_scan_path}")
            continue
        records.append({"participant_id": subject_id, "selected_scan": str(rel_scan_path)})

    if not records:
        raise RuntimeError("No valid selected scans found. Check the TSV entries.")

    oasis_demo = pd.DataFrame(records)
    image_dir = str(args.dataset_root)

    for row in oasis_demo.itertuples(index=False):
        input_path = str(Path(image_dir) / row.selected_scan)
        try:
            preprocess_oasis_subject(
                input_path,
                subject_id=row.participant_id,
                output_root=args.output_root,
                apply_psf=apply_psf,
                psf_fwhm_factor=psf_fwhm_factor,
                skip_existing=skip_existing,
            )
        except Exception as exc:
            print(f"[!] Failed to process {row.participant_id}: {exc}")


if __name__ == "__main__":
    main()
