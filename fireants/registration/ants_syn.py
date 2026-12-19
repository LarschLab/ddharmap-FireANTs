"""ANTs/ITK-faithful SyN (local LarschLab addition).

A re-implementation of ``antsRegistration -t SyN[lr, updateVariance, totalVariance]`` with the ``CC`` metric,
written to reproduce ITK 5.4's ``SyNImageRegistrationMethod`` operator by operator, so that its deformation can be
checked against a saved ANTs run instead of by tuning. It is separate from FireANTs' autograd ``SyNRegistration``
and does not change it.

Conventions (as in ITK):
- Every grid has an ITK geometry (origin, spacing, direction, size). Volumes are tensors ``(Z, Y, X)``;
  displacement fields are ``(Z, Y, X, 3)`` holding physical (LPS) x, y, z components in mm or um, as the images.
- A displacement field ``u`` maps a point ``p`` to ``p + u(p)``.
- Linear interpolation follows ITK: a point is inside a buffer when every continuous index ``c`` satisfies
  ``-0.5 <= c < size - 0.5``; inside, neighbours are clamped to the buffer; outside, images and fields read 0.

The SyN state is two half-transforms on the current level's virtual grid (the shrunk fixed image), each with
a forward and an inverse field: ``fixed_to_middle`` and ``moving_to_middle``. At each iteration the fixed image is
sampled through ``fixed_to_middle``'s inverse and the moving image through the initial transform after
``moving_to_middle``'s inverse; the CC forces update both halves, which are smoothed, composed, smoothed again and
re-inverted twice (ITK ``StartOptimization``).

Source: ITK v5.4.5 ``itkSyNImageRegistrationMethod.hxx``, ``itkANTSNeighborhoodCorrelationImageToImageMetricv4*``,
``itkCentralDifferenceImageFunction.hxx``, ``itkGaussianOperator.hxx``, ``itkComposeDisplacementFieldsImageFilter.hxx``,
``itkInvertDisplacementFieldImageFilter.hxx``, ``itkWindowConvergenceMonitoringFunction.hxx``,
``itkDisplacementFieldTransformParametersAdaptor.hxx``; ANTs ``itkantsRegistrationHelper.hxx`` (preprocessing,
``DownsampleImagesForMetricDerivatives = true``, ``AverageMidPointGradients = false``).
"""
from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Callable, List, Optional, Sequence

import numpy as np
import SimpleITK as sitk
import torch
import torch.nn.functional as F

from fireants.interpolator.grid_sample import _grid_sample_3d  # F.grid_sample, or FireANTs' sampler on MPS


# --------------------------------------------------------------------------------------------- grids


@dataclass
class Grid:
    """ITK image geometry. ``origin``/``spacing`` are xyz; ``size`` is (x, y, z) voxels."""

    origin: np.ndarray
    spacing: np.ndarray
    direction: np.ndarray
    size: tuple

    @classmethod
    def from_sitk(cls, image: sitk.Image) -> "Grid":
        return cls(np.array(image.GetOrigin(), dtype=np.float64), np.array(image.GetSpacing(), dtype=np.float64),
                   np.array(image.GetDirection(), dtype=np.float64).reshape(3, 3), tuple(image.GetSize()))

    @property
    def shape_zyx(self) -> tuple:
        return tuple(self.size[::-1])

    @property
    def index_to_physical(self) -> np.ndarray:
        return self.direction @ np.diag(self.spacing)

    @property
    def physical_to_index(self) -> np.ndarray:
        return np.linalg.inv(self.index_to_physical)

    def points(self, device, dtype) -> torch.Tensor:
        """Physical xyz coordinates of every voxel centre, ``(Z, Y, X, 3)``."""
        zz, yy, xx = torch.meshgrid(*[torch.arange(n, device=device, dtype=dtype) for n in self.shape_zyx], indexing="ij")
        index = torch.stack([xx, yy, zz], dim=-1)
        m = torch.as_tensor(self.index_to_physical, device=device, dtype=dtype)
        return index @ m.T + torch.as_tensor(self.origin, device=device, dtype=dtype)

    def to_sitk(self, array: np.ndarray, is_vector: bool = False) -> sitk.Image:
        image = sitk.GetImageFromArray(array, isVector=is_vector)
        image.SetOrigin(tuple(self.origin)); image.SetSpacing(tuple(self.spacing))
        image.SetDirection(tuple(self.direction.ravel()))
        return image


def ants_level_grids(fixed: sitk.Image, shrink_factors_xyz: Sequence[Sequence[int]]) -> List[Grid]:
    """Virtual grid per level: ITK ``ShrinkImageFilter`` of the fixed image (keeps the physical centre)."""
    return [Grid.from_sitk(sitk.Shrink(fixed, [int(f) for f in factors])) for factors in shrink_factors_xyz]


# --------------------------------------------------------------------------------------------- preprocessing


def ants_winsorize_and_window(image: sitk.Image, lower_quantile: float, upper_quantile: float,
                              bins: int = 256, marginal_scale: float = 10.0) -> sitk.Image:
    """ANTs ``--winsorize-image-intensities``: 256-bin histogram quantiles, then intensity window to [0, 1].

    ITK's histogram with automatic bounds widens the top bin edge by ``(max - min) / (bins * marginal_scale)``
    and interpolates the quantile linearly inside a bin.
    """
    values = sitk.GetArrayViewFromImage(image).astype(np.float64).ravel()
    lo_value, hi_value = float(values.min()), float(values.max())
    top = hi_value + (hi_value - lo_value) / (bins * marginal_scale)
    counts, edges = np.histogram(values, bins=bins, range=(lo_value, top))
    cumulative = np.concatenate([[0.0], np.cumsum(counts)])
    lower, upper = np.interp(np.array([lower_quantile, upper_quantile]) * values.size, cumulative, edges)
    return sitk.IntensityWindowing(image, float(lower), float(upper), 0.0, 1.0)


def ants_preprocess(fixed: sitk.Image, moving: sitk.Image, winsorize: Optional[Sequence[float]] = (0.005, 0.995),
                    histogram_matching: bool = True) -> tuple:
    """ANTs pair preprocessing in float32 (``--float 1``): winsorize+window each, then match moving to fixed."""
    fixed = sitk.Cast(fixed, sitk.sitkFloat32); moving = sitk.Cast(moving, sitk.sitkFloat32)
    if winsorize is not None:
        fixed = ants_winsorize_and_window(fixed, *winsorize)
        moving = ants_winsorize_and_window(moving, *winsorize)
    if histogram_matching:
        moving = sitk.HistogramMatching(moving, fixed, numberOfHistogramLevels=256, numberOfMatchPoints=12,
                                        thresholdAtMeanIntensity=True)
    return fixed, moving


def ants_smooth_for_level(image: sitk.Image, sigma_voxels: float) -> sitk.Image:
    """ITK ImageRegistrationMethodv4 level smoothing: recursive Gaussian, sigma in voxels of this image."""
    if sigma_voxels <= 0:
        return image
    return sitk.SmoothingRecursiveGaussian(image, [sigma_voxels * s for s in image.GetSpacing()])


# --------------------------------------------------------------------------------------------- sampling


def _continuous_index(points: torch.Tensor, grid: Grid) -> torch.Tensor:
    m = torch.as_tensor(grid.physical_to_index, device=points.device, dtype=points.dtype)
    return (points - torch.as_tensor(grid.origin, device=points.device, dtype=points.dtype)) @ m.T


def itk_linear_sample(volume: torch.Tensor, grid: Grid, points: torch.Tensor) -> torch.Tensor:
    """Linear interpolation of a volume ``(Z,Y,X)`` or field ``(Z,Y,X,C)`` at physical points, ITK rules.

    Returns 0 where a point is outside the half-open buffer ``[-0.5, size - 0.5)``.
    """
    index = _continuous_index(points, grid)
    size = torch.as_tensor(grid.size, device=points.device, dtype=points.dtype)
    inside = ((index >= -0.5) & (index < size - 0.5)).all(dim=-1)
    # align_corners=True maps -1/+1 to the first/last voxel centre; "border" clamps neighbours as ITK does
    # between a buffer edge and the half-voxel boundary.
    normalized = 2 * index / torch.clamp(size - 1, min=1) - 1
    channels = volume.unsqueeze(-1) if volume.dim() == 3 else volume
    sampled = _grid_sample_3d(channels.permute(3, 0, 1, 2).unsqueeze(0), normalized.reshape(1, *points.shape[:-1], 3),
                              mode="bilinear", padding_mode="border", align_corners=True)[0].permute(1, 2, 3, 0)
    sampled = sampled * inside.unsqueeze(-1).to(sampled.dtype)
    return sampled[..., 0] if volume.dim() == 3 else sampled


def compose_displacement_fields(displacement: torch.Tensor, warping: torch.Tensor, grid: Grid,
                                points: torch.Tensor) -> torch.Tensor:
    """ITK ComposeDisplacementFieldsImageFilter: ``out(x) = w(x) + u(x + w(x))``, ``u`` = 0 outside its buffer."""
    return warping + itk_linear_sample(displacement, grid, points + warping)


def resample_field_to_grid(field: torch.Tensor, old_grid: Grid, new_grid: Grid) -> torch.Tensor:
    """ITK DisplacementFieldTransformParametersAdaptor: linear resampling onto the next level's grid, 0 outside."""
    return itk_linear_sample(field, old_grid, new_grid.points(field.device, field.dtype))


# --------------------------------------------------------------------------------------------- image gradient


def _half_step_inside(grid: Grid, axis: int, at_index: int, sign: float, coordinate_dtype=np.float32) -> bool:
    """Whether ITK's central difference finds the half-voxel neighbour of an edge voxel inside the buffer.

    Mirrors ITK's arithmetic: the voxel centre (double) is cast to the metric's coordinate type, shifted by
    +/- spacing/2 in that type, converted back to a continuous index (double maths, cast to the coordinate
    type) and compared with the half-open bounds ``[-0.5, size - 0.5)``. The metric's coordinate type is its
    internal computation type: float32 for ``antsRegistration --float 1``, float64 otherwise. The neighbour sits
    exactly on the boundary, so rounding decides, and the decision matters: edge windows give the largest CC
    forces, which set the global step scale.
    """
    ct = coordinate_dtype
    index = np.zeros(3); index[axis] = at_index
    point = (grid.origin + grid.index_to_physical @ index).astype(ct)
    offset = ct(ct(0.5) * grid.spacing[axis])
    point[axis] = ct(point[axis] + ct(sign) * offset)
    c = ct((grid.physical_to_index @ (point.astype(np.float64) - grid.origin))[axis])
    return bool(ct(-0.5) <= c < ct(grid.size[axis] - 1 + 0.5))


def itk_central_difference_gradient(volume: torch.Tensor, grid: Grid, coordinate_dtype=np.float32) -> torch.Tensor:
    """ITK CentralDifferenceImageFunction at each voxel centre (no gradient filter), physical xyz ``(Z,Y,X,3)``.

    Each axis samples the linear interpolant half a voxel either side, which equals ``(m[i+1] - m[i-1]) / 2h``
    inside the grid. At an edge voxel the outer half-step point sits exactly on the buffer boundary: if ITK
    counts it as outside, that component is 0; if inside, it reads the edge value, giving half a one-sided
    difference.
    """
    if not np.allclose(grid.direction, np.eye(3)):
        raise NotImplementedError("itk_central_difference_gradient assumes an identity direction")
    components = []
    for axis in range(3):  # x, y, z
        dim = 2 - axis      # tensor dimension of this axis
        h = float(grid.spacing[axis]); n = grid.size[axis]
        m = volume.movedim(dim, 0)
        g = torch.zeros_like(m)
        if n > 2:
            g[1:-1] = (m[2:] - m[:-2]) / (2 * h)
        if n > 1:
            g[0] = (m[1] - m[0]) / (2 * h) if _half_step_inside(grid, axis, 0, -1.0, coordinate_dtype) else 0.0
            g[-1] = (m[-1] - m[-2]) / (2 * h) if _half_step_inside(grid, axis, n - 1, +1.0, coordinate_dtype) else 0.0
        components.append(g.movedim(0, dim))
    return torch.stack(components, dim=-1)


# --------------------------------------------------------------------------------------------- CC metric


def _box_sum(volume: torch.Tensor, radius: int) -> torch.Tensor:
    """Sum over a (2r+1)^3 window clipped to the grid (zero padding), via separable 1-D convolutions."""
    out = volume.unsqueeze(0).unsqueeze(0)
    ones = torch.ones(2 * radius + 1, device=volume.device, dtype=volume.dtype)
    for dim in range(3):
        shape = [1, 1, 1, 1, 1]; shape[2 + dim] = 2 * radius + 1
        padding = [0, 0, 0]; padding[dim] = radius
        out = F.conv3d(out, ones.reshape(shape), padding=padding)
    return out[0, 0]


def ants_cc_value_and_forces(fixed: torch.Tensor, moving: torch.Tensor, grid: Grid, radius: int,
                             epsilon: float = float(np.finfo(np.float32).eps)) -> tuple:
    """ANTs neighbourhood CC on one virtual grid: metric value and the centre-of-window forces.

    Returns ``(value, force_moving, force_fixed)``. ``force_moving`` is ITK's metric derivative with respect to
    a displacement of the moving image (moving image gradient); ``force_fixed`` is the same with the roles of
    the images swapped. Both point in the direction that increases CC (ITK v4 convention: add to parameters).
    The value is ``-mean(local CC)`` with local CC = 1 in windows whose variance product is below ``epsilon``.
    ``epsilon`` is the machine epsilon of ITK's internal type (float32 for ``--float 1``).
    """
    count = _box_sum(torch.ones_like(fixed), radius)
    sum_f = _box_sum(fixed, radius); sum_m = _box_sum(moving, radius)
    mean_f = sum_f / count; mean_m = sum_m / count
    s_ff = _box_sum(fixed * fixed, radius) - 2 * mean_f * sum_f + count * mean_f * mean_f
    s_mm = _box_sum(moving * moving, radius) - 2 * mean_m * sum_m + count * mean_m * mean_m
    s_fm = _box_sum(fixed * moving, radius) - mean_m * sum_f - mean_f * sum_m + count * mean_m * mean_f
    product = s_ff * s_mm
    defined = product.abs() > epsilon
    local_cc = torch.where(defined, s_fm * s_fm / torch.where(defined, product, torch.ones_like(product)),
                           torch.ones_like(product))
    value = -local_cc.mean()

    valid = (s_ff > epsilon) & (s_mm > epsilon)
    safe_ff = torch.where(valid, s_ff, torch.ones_like(s_ff)); safe_mm = torch.where(valid, s_mm, torch.ones_like(s_mm))
    centred_f = fixed - mean_f; centred_m = moving - mean_m
    common = 2.0 * s_fm / (safe_ff * safe_mm)
    weight_moving = torch.where(valid, common * (centred_f - s_fm / safe_mm * centred_m), torch.zeros_like(common))
    weight_fixed = torch.where(valid, common * (centred_m - s_fm / safe_ff * centred_f), torch.zeros_like(common))
    # free the window statistics before the gradients: peak memory at fine levels
    del count, sum_f, sum_m, mean_f, mean_m, s_ff, s_mm, s_fm, product, defined, local_cc, valid, safe_ff, safe_mm
    del centred_f, centred_m, common
    force_moving = weight_moving.unsqueeze(-1) * itk_central_difference_gradient(moving, grid)
    del weight_moving
    force_fixed = weight_fixed.unsqueeze(-1) * itk_central_difference_gradient(fixed, grid)
    return value, force_moving, force_fixed


# --------------------------------------------------------------------------------------------- field smoothing


def _itk_bessel_i0(y: float) -> float:
    d = abs(y)
    if d < 3.75:
        m = (y / 3.75) ** 2
        return 1.0 + m * (3.5156229 + m * (3.0899424 + m * (1.2067492 + m * (0.2659732 + m * (0.360768e-1 + m * 0.45813e-2)))))
    m = 3.75 / d
    return (math.exp(d) / math.sqrt(d)) * (0.39894228 + m * (0.1328592e-1 + m * (0.225319e-2 + m * (-0.157565e-2 + m * (
        0.916281e-2 + m * (-0.2057706e-1 + m * (0.2635537e-1 + m * (-0.1647633e-1 + m * 0.392377e-2))))))))


def _itk_bessel_i1(y: float) -> float:
    d = abs(y)
    if d < 3.75:
        m = (y / 3.75) ** 2
        acc = d * (0.5 + m * (0.87890594 + m * (0.51498869 + m * (0.15084934 + m * (0.2658733e-1 + m * (0.301532e-2 + m * 0.32411e-3))))))
    else:
        m = 3.75 / d
        acc = 0.2282967e-1 + m * (-0.2895312e-1 + m * (0.1787654e-1 - m * 0.420059e-2))
        acc = 0.39894228 + m * (-0.3988024e-1 + m * (-0.362018e-2 + m * (0.163801e-2 + m * (-0.1031555e-1 + m * acc))))
        acc *= math.exp(d) / math.sqrt(d)
    return -acc if y < 0 else acc


def _itk_bessel_in(n: int, y: float) -> float:
    if y == 0.0:
        return 0.0
    toy = 2.0 / abs(y); qip = acc = 0.0; qi = 1.0
    for j in range(2 * (n + int(math.sqrt(40.0 * n))), 0, -1):
        qim = qip + j * toy * qi; qip = qi; qi = qim
        if abs(qi) > 1.0e10:
            acc *= 1.0e-10; qi *= 1.0e-10; qip *= 1.0e-10
        if j == n:
            acc = qip
    acc *= _itk_bessel_i0(y) / qi
    return -acc if (y < 0.0 and n & 1) else acc


def itk_gaussian_kernel(variance: float, maximum_error: float = 0.001, maximum_width: int = 10**6) -> np.ndarray:
    """ITK GaussianOperator coefficients (discrete Gaussian via modified Bessel functions), symmetric, sum 1."""
    et = math.exp(-variance); cap = 1.0 - maximum_error
    coeff = [et * _itk_bessel_i0(variance), et * _itk_bessel_i1(variance)]
    total = coeff[0] + 2 * coeff[1]
    i = 2
    while total < cap:
        coeff.append(et * _itk_bessel_in(i, variance)); total += 2 * coeff[i]
        if coeff[i] <= 0.0 or len(coeff) > maximum_width:
            break
        i += 1
    half = np.array(coeff) / total
    return np.concatenate([half[:0:-1], half])


def itk_smooth_displacement_field(field: torch.Tensor, variance: float) -> torch.Tensor:
    """SyN GaussianSmoothDisplacementField: separable discrete Gaussian (x, then y, then z; edge-replicating
    boundary), a blend with the input when ``variance < 0.5``, and zero vectors on the grid's outer faces."""
    if variance <= 0.0:
        return field.clone()
    smooth = field.permute(3, 0, 1, 2).unsqueeze(1)  # (3, 1, Z, Y, X): each component separately
    for axis in range(3):  # x, y, z as in ITK
        dim = 2 - axis
        n = field.shape[dim]
        kernel = itk_gaussian_kernel(variance, maximum_width=n)
        r = len(kernel) // 2
        k = torch.as_tensor(kernel, device=field.device, dtype=field.dtype)
        shape = [1, 1, 1, 1, 1]; shape[2 + dim] = len(k)
        pad = [0, 0, 0, 0, 0, 0]; pad[2 * (2 - dim)] = r; pad[2 * (2 - dim) + 1] = r
        smooth = F.conv3d(F.pad(smooth, pad, mode="replicate"), k.reshape(shape))
    smooth = smooth[:, 0].permute(1, 2, 3, 0)
    if variance < 0.5:
        weight = 1.0 - variance / 0.5
        smooth = weight * smooth + (1.0 - weight) * field
    smooth[0] = 0; smooth[-1] = 0; smooth[:, 0] = 0; smooth[:, -1] = 0; smooth[:, :, 0] = 0; smooth[:, :, -1] = 0
    return smooth


def scale_update_field(field: torch.Tensor, grid: Grid, learning_rate: float) -> torch.Tensor:
    """SyN ScaleUpdateField: scale so the largest spacing-normalized vector norm equals ``learning_rate``."""
    spacing = torch.as_tensor(grid.spacing, device=field.device, dtype=field.dtype)
    max_norm = torch.linalg.vector_norm(field / spacing, dim=-1).max()
    return field * (learning_rate / max_norm) if max_norm > 0 else field * learning_rate


# --------------------------------------------------------------------------------------------- inversion


def invert_displacement_field(field: torch.Tensor, initial_inverse: torch.Tensor, grid: Grid, points: torch.Tensor,
                              maximum_iterations: int = 20, mean_error_tolerance: float = 0.001,
                              max_error_tolerance: float = 0.1, enforce_boundary: bool = True) -> torch.Tensor:
    """ITK InvertDisplacementFieldImageFilter with SyN's settings (warm start from ``initial_inverse``).

    Each iteration composes ``field`` after the current inverse, measures the residual in voxels, and moves the
    inverse against the residual with step 0.75 (first iteration) or 0.5, clipping large residuals.
    """
    inverse = initial_inverse  # never modified in place: the first update below makes a new tensor
    spacing = torch.as_tensor(grid.spacing, device=field.device, dtype=field.dtype)
    max_error = mean_error = float("inf")
    iteration = 0
    while iteration < maximum_iterations and max_error > max_error_tolerance and mean_error > mean_error_tolerance:
        iteration += 1
        residual = compose_displacement_fields(field, inverse, grid, points)
        scaled_norm = torch.linalg.vector_norm(residual / spacing, dim=-1)
        mean_error = float(scaled_norm.mean()); max_error = float(scaled_norm.max())
        epsilon = 0.75 if iteration == 1 else 0.5
        update = -residual
        too_big = scaled_norm > epsilon * max_error
        factor = torch.where(too_big, epsilon * max_error / torch.where(too_big, scaled_norm, torch.ones_like(scaled_norm)),
                             torch.ones_like(scaled_norm))
        del residual, scaled_norm, too_big
        inverse = inverse + update * factor.unsqueeze(-1) * epsilon
        del update, factor
        if enforce_boundary:
            inverse[0] = 0; inverse[-1] = 0; inverse[:, 0] = 0; inverse[:, -1] = 0; inverse[:, :, 0] = 0; inverse[:, :, -1] = 0
    return inverse


# --------------------------------------------------------------------------------------------- convergence


def window_convergence_value(window: Sequence[float], total_energy: float) -> float:
    """ITK WindowConvergenceMonitoringFunction: minus the slope at the window end of a single-level linear
    B-spline (two control points) fitted by B-spline approximation to the window's energies / total |energy|.
    """
    n = len(window)
    u = np.arange(n) / (n - 1)
    # ITK's B-spline fitter keeps parametric points inside [0, 1) by pulling 1 back by its B-spline epsilon,
    # 1e-4 (checked against the convergence values logged by antsRegistration).
    u = np.minimum(u, 1.0 - 1e-4)
    z = np.asarray(window, dtype=np.float64) / total_energy
    w = np.stack([1.0 - u, u], axis=1)  # linear B-spline basis on [0, 1]
    w2_sum = (w * w).sum(axis=1)
    delta = w * (z / w2_sum)[:, None]
    phi = (w * w * delta).sum(axis=0) / (w * w).sum(axis=0)
    return -(phi[1] - phi[0])


# --------------------------------------------------------------------------------------------- registration


def _empty_device_cache(device) -> None:
    kind = torch.device(device).type
    if kind == "mps":
        torch.mps.empty_cache()
    elif kind == "cuda":
        torch.cuda.empty_cache()


@dataclass
class HalfTransform:
    forward: torch.Tensor
    inverse: torch.Tensor


def _update_half(half: HalfTransform, force: torch.Tensor, grid: Grid, points: torch.Tensor, update_variance: float,
                 total_variance: float, learning_rate: float) -> HalfTransform:
    """One SyN half-transform update: smooth and scale the force, compose, smooth the total, re-invert twice."""
    update = scale_update_field(itk_smooth_displacement_field(force, update_variance), grid, learning_rate)
    composed = compose_displacement_fields(update, half.forward, grid, points)
    del update
    total = itk_smooth_displacement_field(composed, total_variance)
    del composed
    inverse = invert_displacement_field(total, half.inverse, grid, points)
    forward = invert_displacement_field(inverse, total, grid, points)
    return HalfTransform(forward, inverse)


def _sitk_affine_to_torch(transform: sitk.Transform, device, dtype) -> tuple:
    affine = sitk.AffineTransform(transform)
    matrix = np.array(affine.GetMatrix()).reshape(3, 3); centre = np.array(affine.GetCenter())
    offset = np.array(affine.GetTranslation()) + centre - matrix @ centre
    return torch.as_tensor(matrix, device=device, dtype=dtype), torch.as_tensor(offset, device=device, dtype=dtype)


def ants_syn(fixed: sitk.Image, moving: sitk.Image, initial_transform: Optional[sitk.Transform] = None, *,
             learning_rate: float = 0.25, update_variance: float = 6.0, total_variance: float = 0.1,
             radius: int = 4, iterations: Sequence[int] = (100, 70, 50),
             shrink_factors_xyz: Sequence[Sequence[int]] = ((8, 8, 8), (4, 4, 4), (2, 2, 2)),
             smoothing_sigmas_voxels: Sequence[float] = (3, 2, 1),
             convergence_threshold: float = 1e-6, convergence_window: int = 10,
             winsorize: Optional[Sequence[float]] = (0.005, 0.995), histogram_matching: bool = True,
             device: str = "cpu", dtype: torch.dtype = torch.float64,
             log: Optional[Callable[[int, int, float, float], None]] = None) -> dict:
    """Run ANTs-faithful SyN. ``fixed`` stays fixed; ``moving`` is pulled through ``initial_transform`` then SyN.

    Returns a dict with ``forward`` and ``inverse`` displacement fields (SimpleITK vector images on the last
    level's grid, the same as ANTs' ``1Warp``/``1InverseWarp``), the per-iteration ``metric`` values per level
    and the number of ``iterations_run`` per level.
    """
    fixed_pre, moving_pre = ants_preprocess(fixed, moving, winsorize, histogram_matching)
    grids = ants_level_grids(fixed, shrink_factors_xyz)
    affine = _sitk_affine_to_torch(initial_transform if initial_transform is not None else sitk.AffineTransform(3),
                                   device, dtype)
    fixed_grid = Grid.from_sitk(fixed_pre); moving_grid = Grid.from_sitk(moving_pre)
    half_fixed = half_moving = None
    metrics: List[List[float]] = []; iterations_run: List[int] = []
    previous_grid = None
    for level, grid in enumerate(grids):
        to_t = lambda img: torch.as_tensor(sitk.GetArrayFromImage(img), device=device).to(dtype)
        fixed_smooth = to_t(ants_smooth_for_level(fixed_pre, smoothing_sigmas_voxels[level]))
        moving_smooth = to_t(ants_smooth_for_level(moving_pre, smoothing_sigmas_voxels[level]))
        points = grid.points(device, dtype)
        if level == 0:
            zero = torch.zeros(*grid.shape_zyx, 3, device=device, dtype=dtype)
            half_fixed = HalfTransform(zero.clone(), zero.clone()); half_moving = HalfTransform(zero.clone(), zero.clone())
        else:
            for half in (half_fixed, half_moving):
                half.forward = resample_field_to_grid(half.forward, previous_grid, grid)
                half.inverse = resample_field_to_grid(half.inverse, previous_grid, grid)
        energies: List[float] = []; total_energy = 0.0; level_metrics: List[float] = []
        iteration = 0
        while iteration < iterations[level]:
            iteration += 1
            fixed_points = points + half_fixed.inverse
            moving_points = (points + half_moving.inverse) @ affine[0].T + affine[1]
            fixed_mid = itk_linear_sample(fixed_smooth, fixed_grid, fixed_points)
            del fixed_points
            moving_mid = itk_linear_sample(moving_smooth, moving_grid, moving_points)
            del moving_points
            value, force_moving, force_fixed = ants_cc_value_and_forces(fixed_mid, moving_mid, grid, radius)
            del fixed_mid, moving_mid
            # Both forces come from the same midpoint images, and each half's update depends only on its own
            # force and its own previous fields, so each half can be replaced as soon as it is updated.
            half_fixed = _update_half(half_fixed, force_moving, grid, points, update_variance, total_variance, learning_rate)
            del force_moving
            half_moving = _update_half(half_moving, force_fixed, grid, points, update_variance, total_variance, learning_rate)
            del force_fixed
            metric = float(value)
            level_metrics.append(metric)
            energies.append(metric); total_energy += abs(metric)
            energies = energies[-convergence_window:]
            convergence = (window_convergence_value(energies, total_energy) if len(energies) >= convergence_window
                           else float("inf"))
            if log is not None:
                log(level, iteration, metric, convergence)
            if convergence < convergence_threshold:
                break
        metrics.append(level_metrics); iterations_run.append(iteration)
        previous_grid = grid
        del fixed_smooth, moving_smooth, points
        _empty_device_cache(device)
    points = previous_grid.points(device, dtype)
    forward = compose_displacement_fields(half_moving.inverse, half_fixed.forward, previous_grid, points)
    inverse = compose_displacement_fields(half_fixed.inverse, half_moving.forward, previous_grid, points)
    to_img = lambda t: previous_grid.to_sitk(t.detach().cpu().numpy(), is_vector=True)
    return {"forward": to_img(forward), "inverse": to_img(inverse), "metric": metrics, "iterations_run": iterations_run,
            "grids": grids}
