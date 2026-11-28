import hashlib
import os
from typing import Optional, Tuple, Sequence, Tuple as _Tuple

import nibabel as nib
import nibabel.processing as nip
import numpy as np
import torch
from torch.utils.data import Dataset

from multi_contrast_inr.dataset import _BaseDataset
from multi_contrast_inr.dataset_utils import norm_grid


def _image_dir_tag(image_dir: str, length: int = 8) -> str:
	"""Short stable digest of the absolute `image_dir`, used in the cache filename
	so datasets from different directories never share a cache."""
	canonical = os.path.normpath(os.path.abspath(image_dir))
	return hashlib.sha256(canonical.encode("utf-8")).hexdigest()[:length]


VALID_INTENSITY_NORMALIZATIONS = ("global", "per_view")


def _foreground_threshold(volume, fraction=0.1):
	"""Crude foreground cut: a fraction of the 99.9th percentile of positive voxels."""
	positive = volume[volume > 0]
	if positive.size == 0:
		return 0.0
	return float(fraction * np.percentile(positive, 99.9))


def per_view_intensity_scale(ref_img, other_img, min_overlap_voxels=1000):
	"""Scale factor putting `other_img` on `ref_img`'s intensity scale.

	Ratio of foreground medians over the anatomy both views share (`other_img`
	resampled onto `ref_img`'s grid). Scale only, no offset, so background stays at 0.
	"""
	resampled = nip.resample_from_to(
		other_img, (ref_img.shape[:3], ref_img.affine), order=1, cval=0
	)
	ref = np.asarray(ref_img.get_fdata(dtype=np.float32))
	other = np.asarray(resampled.get_fdata(dtype=np.float32))

	mask = (ref > _foreground_threshold(ref)) & (other > _foreground_threshold(other))
	n = int(mask.sum())
	if n < min_overlap_voxels:
		# Too little shared anatomy: fall back to each view's own foreground.
		print(f"[!] per-view intensity scale: only {n} overlapping foreground voxels; "
			  f"falling back to whole-volume medians, which the differing fields of "
			  f"view will bias.")
		ref_vals = ref[ref > _foreground_threshold(ref)]
		other_vals = other[other > _foreground_threshold(other)]
	else:
		ref_vals, other_vals = ref[mask], other[mask]

	if ref_vals.size == 0 or other_vals.size == 0:
		print("[!] per-view intensity scale: one view has no foreground at all; "
			  "leaving the view unscaled.")
		return 1.0

	ref_med, other_med = float(np.median(ref_vals)), float(np.median(other_vals))
	if not (ref_med > 0 and other_med > 0):
		print("[!] per-view intensity scale: non-positive median; leaving the view "
			  "unscaled.")
		return 1.0
	return ref_med / other_med


def robust_intensity_ceiling(volumes, percentile):
	"""Shared intensity ceiling: the highest per-view foreground `percentile`.

	Removes the extreme tail (e.g. inflow spikes) so it does not set the
	normalization range for every view.
	"""
	if not (0 < float(percentile) <= 100):
		raise ValueError(f"percentile must be in (0, 100], got {percentile!r}")
	ceilings = []
	for volume in volumes:
		arr = np.asarray(volume, dtype=np.float32)
		foreground = arr[arr > _foreground_threshold(arr)]
		if foreground.size:
			ceilings.append(float(np.percentile(foreground, float(percentile))))
	if not ceilings:
		return None
	return max(ceilings)


def _resolve_subject_file(image_dir: str, subject_id: str, suffix: str = "") -> str:
	"""Resolve subject files in nested-preferred, flat-fallback layout."""
	suffix_part = f"_{suffix}" if suffix else ""
	nested_path = os.path.join(image_dir, subject_id, f"{subject_id}{suffix_part}.nii.gz")
	flat_path = os.path.join(image_dir, f"{subject_id}{suffix_part}.nii.gz")

	if os.path.exists(nested_path):
		return nested_path
	if os.path.exists(flat_path):
		return flat_path
	return nested_path


def get_coordinate_grid(shape, affine, intensity=None):
	"""Coordinate-grid dict for a (shape, affine) geometry; 'intensity' only if given."""
	(x, y, z) = (int(s) for s in shape)
	img_affine = np.asarray(affine, dtype=np.float64)

	X = np.linspace(0, x - 1, x)
	Y = np.linspace(0, y - 1, y)
	Z = np.linspace(0, z - 1, z)
	points = np.meshgrid(X, Y, Z, indexing='ij')
	points = np.stack(points).transpose(1, 2, 3, 0).reshape(-1, 3)
	coordinates_arr = np.asarray(
		nib.affines.apply_affine(img_affine, points), dtype=np.float32
	)

	image_dict = {
		'affine': torch.tensor(img_affine),
		'origin': torch.tensor(np.array([0])),
		'spacing': torch.tensor(nib.affines.voxel_sizes(img_affine)),
		'dim': torch.tensor(np.array([x, y, z])),
		'coordinates': torch.tensor(coordinates_arr, dtype=torch.float32),
	}
	if intensity is not None:
		label_arr = np.asarray(intensity, dtype=np.float32)
		image_dict['intensity'] = torch.tensor(
			label_arr, dtype=torch.float32
		).view(-1, 1)
	return image_dict


def get_image_coordinate_grid_nib(image: nib.Nifti1Image):
	image_dict = get_coordinate_grid(
		image.shape, image.affine, intensity=image.get_fdata().flatten()
	)
	# Header-derived spacing, as stored in the preprocessed_data/*.pt cache.
	image_dict['spacing'] = torch.tensor(np.array(image.header["pixdim"][1:4]))
	return image_dict

class MultiViewDataset(_BaseDataset):
	r"""Paired multi-view dataset (modified from multi_contrast_inr/dataset.py).

	Parameters
	----------
	coordinates_minmax, intensity_minmax : optional external normalization override
		By default the coordinate/intensity range is computed from the two
		contrasts given. For a third view trained with a shared model, pass the
		primary dataset's ``.coordinates_minmax`` and
		``(.intensity_min, .intensity_max)`` to use the same normalized frame.
	"""

	def __init__(self, image_dir: str = "", name="BrainLesionDataset",
				 subject_id: str = "123456",
				 contrast1_LR_str: str = 'axial_LR',
				 contrast2_LR_str: str = 'coronal_LR',
				 coordinates_minmax: Optional[Sequence[float]] = None,
				 intensity_minmax: Optional[_Tuple[float, float]] = None,
				 intensity_normalization: str = "global",
				 intensity_clip_percentile: Optional[float] = None):
		super(MultiViewDataset, self).__init__(image_dir)
		if intensity_normalization not in VALID_INTENSITY_NORMALIZATIONS:
			raise ValueError(
				f"intensity_normalization must be one of "
				f"{VALID_INTENSITY_NORMALIZATIONS}, got {intensity_normalization!r}."
			)
		self.intensity_normalization = intensity_normalization
		if intensity_clip_percentile is not None:
			intensity_clip_percentile = float(intensity_clip_percentile)
			if not (0 < intensity_clip_percentile <= 100):
				raise ValueError(
					f"intensity_clip_percentile must be in (0, 100], got "
					f"{intensity_clip_percentile!r}."
				)
		self.intensity_clip_percentile = intensity_clip_percentile
		self.dataset_name = name
		self.subject_id = subject_id
		self.contrast1_LR_str = contrast1_LR_str
		self.contrast2_LR_str = contrast2_LR_str
		# No isotropic reference for "prostate" projects: the GT slot points at the LR.
		if 'prostate' in name:
			self.contrast1_GT_str = contrast1_LR_str
			self.contrast2_GT_str = contrast2_LR_str
		else:
			self.contrast1_GT_str = ""
			self.contrast2_GT_str = ""

		# External normalization override (None: compute from the two contrasts).
		self._coordinates_minmax_override = (
			[float(coordinates_minmax[0]), float(coordinates_minmax[1])]
			if coordinates_minmax is not None else None
		)
		self._intensity_minmax_override = (
			(float(intensity_minmax[0]), float(intensity_minmax[1]))
			if intensity_minmax is not None else None
		)

		# Non-default normalization / clipping change the stored intensities, so
		# they are part of the cache name.
		norm_tag = (
			"" if self.intensity_normalization == "global"
			else f"_{self.intensity_normalization}"
		)
		clip_tag = (
			"" if self.intensity_clip_percentile is None
			else f"_clip{self.intensity_clip_percentile:g}"
		)
		self.dataset_name = (
			f'preprocessed_data/{self.dataset_name}_'
			f'{self.subject_id}_'
			f'{self.contrast1_LR_str}_{self.contrast1_GT_str}_'
			f'{self.contrast2_LR_str}_{self.contrast2_GT_str}_'
			f'{_image_dir_tag(self.image_dir)}'
			f'{norm_tag}'
			f'{clip_tag}'
			f'.pt'
		)

		print(self.dataset_name)
		self.lr_contrast1 = _resolve_subject_file(
			self.image_dir,
			self.subject_id,
			self.contrast1_LR_str,
		)
		self.lr_contrast2 = _resolve_subject_file(
			self.image_dir,
			self.subject_id,
			self.contrast2_LR_str,
		)
		self.gt_contrast1 = _resolve_subject_file(
			self.image_dir,
			self.subject_id,
			self.contrast1_GT_str,
		)
		self.gt_contrast2 = _resolve_subject_file(
			self.image_dir,
			self.subject_id,
			self.contrast2_GT_str,
		)

		if os.path.isfile(self.dataset_name):
			print("Dataset available.")
			dataset = torch.load(self.dataset_name, weights_only=False)
			if "intensity_min" not in dataset or "intensity_max" not in dataset:
				print("Cache missing intensity_min/intensity_max, reprocessing...")
				os.remove(self.dataset_name)
				self.len = 0
				self._process()
			elif self._cache_conflicts_with_override(dataset):
				# Cache built under a different normalization than requested.
				print(
					"Cache exists but does not match the requested "
					"coordinates_minmax/intensity_minmax override; "
					"reprocessing with the requested range..."
				)
				os.remove(self.dataset_name)
				self.len = 0
				self._process()
			else:
				self.data1 = dataset["data1"]
				self.label1 = dataset["label1"]
				self.data2 = dataset["data2"]
				self.label2 = dataset["label2"]
				self.affine1 = dataset["affine1"]
				self.dim1 = dataset["dim1"]
				self.coordinates1 = dataset["coordinates1"]
				self.affine2 = dataset["affine2"]
				self.dim2 = dataset["dim2"]
				self.coordinates2 = dataset["coordinates2"]
				self.len = dataset["len"]
				self.gt_contrast1 = dataset["gt_contrast1"]
				self.gt_contrast2 = dataset["gt_contrast2"]
				self.coordinates_minmax = dataset["coordinates_minmax"]
				self.intensity_min = dataset["intensity_min"]
				self.intensity_max = dataset["intensity_max"]
				# Older caches: no per-view factor and no clipping.
				self.intensity_scale2 = dataset.get("intensity_scale2", 1.0)
				self.intensity_clip_ceiling = dataset.get("intensity_clip_ceiling", None)
				print("Skipped preprocessing.")

		else:
			self.len = 0
			self._process()

	def _cache_conflicts_with_override(self, cached_dataset, tol: float = 1e-6) -> bool:
		"""True if an override was requested and the cached values don't match it."""
		if self._intensity_minmax_override is not None:
			cached_i = (cached_dataset["intensity_min"], cached_dataset["intensity_max"])
			if (
				abs(cached_i[0] - self._intensity_minmax_override[0]) > tol
				or abs(cached_i[1] - self._intensity_minmax_override[1]) > tol
			):
				return True
		if self._coordinates_minmax_override is not None:
			cached_c = cached_dataset["coordinates_minmax"]
			if (
				abs(float(cached_c[0]) - self._coordinates_minmax_override[0]) > tol
				or abs(float(cached_c[1]) - self._coordinates_minmax_override[1]) > tol
			):
				return True
		return False

	def __len__(self):
		return self.len

	def __getitem__(self, idx) -> Tuple[dict, dict]:
		data1 = self.data1[idx]
		label1 = self.label1[idx]
		data2 = self.data2[idx]
		label2 = self.label2[idx]
		return (data1, label1), (data2, label2)

	def get_coordinates1(self):
		return self.coordinates1

	def get_affine1(self):
		return self.affine1

	def get_dim1(self):
		return self.dim1


	def get_coordinates2(self):
		return self.coordinates2

	def get_affine2(self):
		return self.affine2

	def get_dim2(self):
		return self.dim2

	def get_intensity_minmax(self):
		return self.intensity_min, self.intensity_max

	def get_foreground_mask1(self):
		"""Foreground mask for contrast1 grid (True = brain, False = background/padding)."""
		n = int(self.dim1.prod())
		return self.label1[:n, 0] != -1.0

	def get_foreground_mask2(self):
		"""Foreground mask for contrast2 grid (True = brain, False = background/padding)."""
		n = int(self.dim2.prod())
		return self.label2[:n, 0] != -1.0

	def get_contrast1_gt(self):
		return self.gt_contrast1

	def get_contrast2_gt(self):
		return self.gt_contrast2

	def _process(self):
		print(f"Using {self.lr_contrast1} as contrast1.")
		print(f"Using {self.lr_contrast2} as contrast2.")
		print(f"Using {self.gt_contrast1} as gt contrast1.")
		print(f"Using {self.gt_contrast2} as gt contrast2.")

		lr_img1 = nib.load(str(self.lr_contrast1))
		lr_img2 = nib.load(str(self.lr_contrast2))
		contrast1_dict = get_image_coordinate_grid_nib(lr_img1)
		contrast2_dict = get_image_coordinate_grid_nib(lr_img2)
		data_contrast1 = contrast1_dict["coordinates"]
		data_contrast2 = contrast2_dict["coordinates"]

		min1, max1 = data_contrast1.min(), data_contrast1.max()
		min2, max2 = data_contrast2.min(), data_contrast2.max()

		if self._coordinates_minmax_override is not None:
			min_c, max_c = self._coordinates_minmax_override
			print(f"Using EXTERNALLY PROVIDED coordinate range: {min_c, max_c} "
				  f"(this instance's own contrasts spanned {min1, max1} and {min2, max2})")
		else:
			min_c, max_c = np.min(np.array([min1, min2])), np.max(np.array([max1, max2]))
		self.coordinates_minmax = [min_c, max_c]

		print(f'Min/Max of Contrast 1 {min1, max1}')
		print(f'Min/Max of Contrast 2 {min2, max2}')
		print(f'Global Min/Max of Contrasts used for normalization {min_c, max_c}')

		data_contrast1 = norm_grid(data_contrast1, xmin=min_c, xmax=max_c)
		data_contrast2 = norm_grid(data_contrast2, xmin=min_c, xmax=max_c)

		labels_contrast1 = contrast1_dict["intensity"]
		labels_contrast2 = contrast2_dict["intensity"]

		# per_view: scale contrast2 onto contrast1 before the pooled min/max.
		self.intensity_scale2 = 1.0
		if self.intensity_normalization == "per_view":
			self.intensity_scale2 = per_view_intensity_scale(lr_img1, lr_img2)
			print(f"[*] per-view intensity normalization: scaling "
				  f"{self.contrast2_LR_str} by x{self.intensity_scale2:.4f} onto "
				  f"{self.contrast1_LR_str}")
			labels_contrast2 = labels_contrast2 * self.intensity_scale2

		Imin1, Imax1 = labels_contrast1.min(), labels_contrast1.max()
		Imin2, Imax2 = labels_contrast2.min(), labels_contrast2.max()

		# Optional robust ceiling, used instead of the pooled raw max.
		self.intensity_clip_ceiling = None
		if self.intensity_clip_percentile is not None:
			self.intensity_clip_ceiling = robust_intensity_ceiling(
				(labels_contrast1, labels_contrast2), self.intensity_clip_percentile
			)

		if self._intensity_minmax_override is not None:
			min_I, max_I = self._intensity_minmax_override
			print(f"Using EXTERNALLY PROVIDED intensity range: {min_I, max_I} "
				  f"(this instance's own contrasts spanned {Imin1, Imax1} and {Imin2, Imax2})")
		elif self.intensity_clip_ceiling is not None:
			min_I = np.min(np.array([Imin1, Imin2]))
			max_I = self.intensity_clip_ceiling
			print(f"[*] robust intensity ceiling (p{self.intensity_clip_percentile:g} of each "
				  f"view's own foreground, whichever is highest): {max_I:.1f}, against a "
				  f"pooled raw max of {float(np.max(np.array([Imax1, Imax2]))):.1f}")
		else:
			min_I, max_I = np.min(np.array([Imin1, Imin2])), np.max(np.array([Imax1, Imax2]))
		self.intensity_min = float(min_I)
		self.intensity_max = float(max_I)

		# Clip in both branches so targets stay within [-1, 1].
		if self.intensity_clip_percentile is not None:
			labels_contrast1 = torch.clamp(
				labels_contrast1, min=self.intensity_min, max=self.intensity_max
			)
			labels_contrast2 = torch.clamp(
				labels_contrast2, min=self.intensity_min, max=self.intensity_max
			)

		def min_max_scale(X, x_min, x_max, s_min=-1, s_max=1):
			return (X - x_min) / (x_max - x_min) * (s_max - s_min) + s_min

		labels_contrast1 = min_max_scale(labels_contrast1, min_I, max_I)
		labels_contrast2 = min_max_scale(labels_contrast2, min_I, max_I)

		# Padding = -1, the same value as normalized background, so the training
		# mask (label != -1.0) excludes both.
		data_length = np.max([len(data_contrast1),len(data_contrast2)])
		data_template = torch.ones((data_length, 3)) * -1
		label_template = torch.ones((data_length, 1)) * -1

		self.data1 = data_template.clone()
		self.label1 = label_template.clone()
		self.data2 = data_template.clone()
		self.label2 = label_template.clone()

		self.coordinates1 = data_contrast1
		self.coordinates2 = data_contrast2
		self.data1[:len(data_contrast1)] = data_contrast1
		self.data2[:len(data_contrast2)] = data_contrast2
		self.label1[:len(labels_contrast1)] = labels_contrast1.clone()
		self.label2[:len(labels_contrast2)] = labels_contrast2.clone()

		self.len = len(self.label2)

		# GT image (not clipped), kept for downstream metrics.
		gt_contrast1_dict = get_image_coordinate_grid_nib(nib.load(str(self.gt_contrast1)))
		self.gt_contrast1 = min_max_scale(gt_contrast1_dict["intensity"], min_I, max_I)
		self.affine1 = contrast1_dict["affine"]
		self.dim1 = contrast1_dict["dim"]

		self.affine2 = contrast2_dict["affine"]
		self.dim2 = contrast2_dict["dim"]

		# Cache the processed dataset to avoid repeating preprocessing.
		dataset = {
			'len': self.len,
			'data1': self.data1,
			'label1': self.label1,
			'data2': self.data2,
			'label2': self.label2,
			'affine1': self.affine1,
			'dim1': self.dim1,
			'coordinates1': self.coordinates1,
			'coordinates_minmax': self.coordinates_minmax,
			'affine2': self.affine2,
			'dim2': self.dim2,
			'coordinates2': self.coordinates2,
			'gt_contrast1': self.gt_contrast1,
			'gt_contrast2': self.gt_contrast2,
			'intensity_min': self.intensity_min,
			'intensity_max': self.intensity_max,
			'intensity_scale2': self.intensity_scale2,
			'intensity_clip_ceiling': self.intensity_clip_ceiling,
		}
		if not os.path.exists(os.path.join(os.getcwd(), os.path.split(self.dataset_name)[0])):
			os.makedirs(os.path.join(os.getcwd(), os.path.split(self.dataset_name)[0]))

		torch.save(dataset, self.dataset_name)


class InferDataset(Dataset):
	def __init__(self, grid):
		super(InferDataset, self, ).__init__()
		self.grid = grid

	def __len__(self):
		return len(self.grid)

	def __getitem__(self, idx):
		data = self.grid[idx]
		return data
