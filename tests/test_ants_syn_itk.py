"""Operator-level checks of fireants.registration.ants_syn against ITK (via SimpleITK) or closed forms.

Each test targets one ITK operator that ANTs SyN uses; together with the replay of a saved ANTs run
(docs/ants-parity/README.md) they pin the implementation to ITK 5.4 behaviour. CPU, float64.
"""
import numpy as np
import pytest
import SimpleITK as sitk
import torch
from scipy.special import ive

from fireants.registration import ants_syn as A

DT = torch.float64


def _image(array_zyx, origin=(1.3, -2.1, 0.7), spacing=(0.9, 1.1, 2.5)):
    img = sitk.GetImageFromArray(array_zyx)
    img.SetOrigin(origin); img.SetSpacing(spacing)
    return img


def _field_image(field_zyx3, like):
    img = sitk.GetImageFromArray(field_zyx3, isVector=True)
    img.CopyInformation(like)
    return img


def test_linear_sample_matches_itk_resample_including_buffer_edges():
    rng = np.random.default_rng(0)
    moving = _image(rng.random((7, 9, 8)))
    reference = _image(np.zeros((12, 14, 13)), origin=(-1.0, -4.0, -3.0), spacing=(0.8, 0.9, 1.7))
    affine = sitk.AffineTransform(3)
    affine.SetMatrix([1.02, 0.05, -0.03, -0.04, 0.97, 0.06, 0.02, -0.05, 1.05]); affine.SetTranslation((0.4, -0.3, 0.5))
    expected = sitk.GetArrayFromImage(sitk.Resample(moving, reference, affine, sitk.sitkLinear, 0.0))
    mat, off = A._sitk_affine_to_torch(affine, "cpu", DT)
    points = A.Grid.from_sitk(reference).points("cpu", DT) @ mat.T + off
    got = A.itk_linear_sample(torch.as_tensor(sitk.GetArrayFromImage(moving)), A.Grid.from_sitk(moving), points)
    assert (expected != 0).any() and (expected == 0).any()  # the test covers both inside and outside points
    np.testing.assert_allclose(got.numpy(), expected, atol=1e-12)


def test_inversion_matches_itk_invert_displacement_field():
    shape = (10, 12, 11)
    zz, yy, xx = np.meshgrid(*[np.arange(n) for n in shape], indexing="ij")
    field = np.stack([0.6 * np.sin(yy / 3.0), 0.4 * np.cos(xx / 4.0), 0.5 * np.sin(zz / 2.5 + xx / 5.0)], -1)
    like = _image(np.zeros(shape), spacing=(1.0, 1.2, 0.8))
    expected = sitk.GetArrayFromImage(sitk.InvertDisplacementField(_field_image(field, like), 20, 0.1, 0.001, True))
    grid = A.Grid.from_sitk(like)
    got = A.invert_displacement_field(torch.as_tensor(field), torch.zeros_like(torch.as_tensor(field)), grid,
                                      grid.points("cpu", DT))
    np.testing.assert_allclose(got.numpy(), expected, atol=1e-6)


@pytest.mark.parametrize("variance", [0.1, 0.49, 0.5, 2.0, 6.0])
def test_gaussian_kernel_is_itk_discrete_gaussian(variance):
    kernel = A.itk_gaussian_kernel(variance)
    radius = len(kernel) // 2
    exact = ive(np.abs(np.arange(-radius, radius + 1)), variance)
    np.testing.assert_allclose(kernel, exact / exact.sum(), rtol=1e-6)
    # ITK stops once the unnormalized two-sided sum reaches 1 - maximum error
    assert ive(np.abs(np.arange(-radius, radius + 1)), variance).sum() >= 0.999
    assert ive(np.abs(np.arange(-radius + 1, radius)), variance).sum() < 0.999


def test_small_variance_smoothing_blends_with_input_and_pins_the_boundary():
    field = torch.zeros(9, 9, 9, 3, dtype=DT)
    field[4, 4, 4] = torch.tensor([1.0, -2.0, 0.5], dtype=DT)
    field[0, 3, 3] = 7.0  # on a face: must be zeroed
    smooth = A.itk_smooth_displacement_field(field, 0.1)
    k = A.itk_gaussian_kernel(0.1)
    centre = k[len(k) // 2] ** 3
    np.testing.assert_allclose(smooth[4, 4, 4].numpy(), (0.8 * centre + 0.2) * field[4, 4, 4].numpy(), rtol=1e-12)
    assert torch.all(smooth[0] == 0) and torch.all(smooth[:, :, -1] == 0)


def test_update_scaling_sets_largest_voxel_step_to_learning_rate():
    grid = A.Grid.from_sitk(_image(np.zeros((4, 5, 6)), spacing=(2.0, 3.0, 8.0)))
    field = torch.zeros(4, 5, 6, 3, dtype=DT)
    field[1, 2, 3] = torch.tensor([0.0, 0.0, 16.0], dtype=DT)   # 2 voxels along z
    field[2, 2, 2] = torch.tensor([2.0, 0.0, 0.0], dtype=DT)    # 1 voxel along x
    scaled = A.scale_update_field(field, grid, 0.25)
    np.testing.assert_allclose(scaled[1, 2, 3].numpy(), [0.0, 0.0, 2.0])
    np.testing.assert_allclose(scaled[2, 2, 2].numpy(), [0.25, 0.0, 0.0])


def _brute_force_cc_force(f, m, grid, radius, z, y, x):
    sl = tuple(slice(max(c - radius, 0), c + radius + 1) for c in (z, y, x))
    fw, mw = f[sl], m[sl]
    fc, mc = f[z, y, x] - fw.mean(), m[z, y, x] - mw.mean()
    sff = ((fw - fw.mean()) ** 2).sum(); smm = ((mw - mw.mean()) ** 2).sum(); sfm = ((fw - fw.mean()) * (mw - mw.mean())).sum()
    grad = A.itk_central_difference_gradient(torch.as_tensor(m), grid)[z, y, x].numpy()
    return 2 * sfm / (sff * smm) * (fc - sfm / smm * mc) * grad, sfm * sfm / (sff * smm)


def test_cc_force_is_the_centre_of_window_term_with_clipped_edge_windows():
    rng = np.random.default_rng(1)
    f = rng.random((9, 10, 11)); m = 0.6 * f + 0.4 * rng.random((9, 10, 11))
    grid = A.Grid.from_sitk(_image(f, spacing=(1.0, 1.5, 2.0)))
    value, force_moving, force_fixed = A.ants_cc_value_and_forces(torch.as_tensor(f), torch.as_tensor(m), grid, 2)
    local = []
    for z, y, x in [(4, 5, 5), (0, 0, 0), (8, 9, 3), (2, 0, 10)]:  # interior, corner, corner, face
        expected, cc = _brute_force_cc_force(f, m, grid, 2, z, y, x)
        np.testing.assert_allclose(force_moving[z, y, x].numpy(), expected, rtol=1e-10, atol=1e-14)
        swapped, _ = _brute_force_cc_force(m, f, grid, 2, z, y, x)
        np.testing.assert_allclose(force_fixed[z, y, x].numpy(), swapped, rtol=1e-10, atol=1e-14)
    full = [_brute_force_cc_force(f, m, grid, 2, z, y, x)[1] for z in range(9) for y in range(10) for x in range(11)]
    np.testing.assert_allclose(float(value), -np.mean(full), rtol=1e-12)


def test_cc_force_is_zero_where_a_window_has_no_variance():
    f = torch.rand(6, 6, 6, dtype=DT); m = torch.zeros(6, 6, 6, dtype=DT)
    grid = A.Grid.from_sitk(_image(np.zeros((6, 6, 6))))
    value, force_moving, force_fixed = A.ants_cc_value_and_forces(f, m, grid, 1)
    assert float(value) == -1.0  # ITK counts a degenerate window as local CC = 1
    assert torch.all(force_moving == 0) and torch.all(force_fixed == 0)


def test_central_difference_edges_follow_the_half_open_buffer():
    grid = A.Grid.from_sitk(_image(np.zeros((5, 5, 5)), origin=(0.0, 0.0, 0.0), spacing=(1.0, 1.0, 1.0)))
    ramp = torch.arange(5, dtype=DT).reshape(1, 1, 5).expand(5, 5, 5).clone() * 3.0  # 3 per voxel along x
    grad = A.itk_central_difference_gradient(ramp, grid)
    assert torch.allclose(grad[:, :, 1:-1, 0], torch.full_like(grad[:, :, 1:-1, 0], 3.0))
    # first voxel: the -0.5 neighbour is inside (exact arithmetic), so half a one-sided difference;
    # last voxel: size - 0.5 is outside the half-open buffer, so 0.
    assert torch.allclose(grad[:, :, 0, 0], torch.full_like(grad[:, :, 0, 0], 1.5))
    assert torch.all(grad[:, :, -1, 0] == 0)


# Metric values (iterations 1-14) and convergence values (from iteration 10) logged by antsRegistration
# (antspyx 0.6.3, ITK 5.4) for the L395 crop, level 1.
LOGGED_METRIC = [-3.474267721176e-01, -3.623686134815e-01, -3.772582709789e-01, -3.885895014000e-01,
                 -3.976059258000e-01, -4.043267965317e-01, -4.095169901848e-01, -4.132733047009e-01,
                 -4.160459339619e-01, -4.182909727097e-01, -4.198654890060e-01, -4.212033152580e-01,
                 -4.223687648773e-01, -4.233076274395e-01]
LOGGED_CONVERGENCE = [1.112136710435e-02, 7.886715233326e-03, 5.470730364323e-03, 3.822033759207e-03,
                      2.687832107767e-03]


def test_window_convergence_matches_logged_ants_values():
    for k, logged in zip(range(10, 15), LOGGED_CONVERGENCE):
        window = LOGGED_METRIC[k - 10:k]
        total = float(np.abs(LOGGED_METRIC[:k]).sum())
        assert A.window_convergence_value(window, total) == pytest.approx(logged, rel=1e-3)


def test_level_grids_are_itk_shrinks_centred_on_the_fixed_image():
    fixed = _image(np.zeros((88, 384, 384), dtype=np.float32), origin=(116.3, 108.0, 112.0), spacing=(0.596, 0.596, 2.0))
    (grid,) = A.ants_level_grids(fixed, [[12, 12, 4]])
    assert grid.size == (32, 32, 22)
    np.testing.assert_allclose(grid.spacing, [0.596 * 12, 0.596 * 12, 8.0])
    first = np.array(fixed.GetOrigin()) + 0.5 * (grid.spacing - np.array(fixed.GetSpacing()))
    np.testing.assert_allclose(grid.origin, first)
