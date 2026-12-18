"""Synthetic checks for the ANTs-SyN parity fixes (see docs/ants-parity/README.md).

Every expected value comes from a closed form, not from the code under test.
All tests run on CPU in a few seconds.
"""
from types import SimpleNamespace

import pytest
import torch
import torch.nn.functional as F

from fireants.utils.warputils import InverseConsistencyOperator
from fireants.registration.syn import compose_midpoint_warps


def identity_grid(size):
    """Normalized [-1, 1] coordinates, shape [1, *size, 3]; component 0 varies along the last axis."""
    theta = torch.eye(3, 4)[None]
    return F.affine_grid(theta, [1, 1, *size], align_corners=True)


def z_shear(size, amplitude=0.03):
    """Displacement along component 0 that depends only on component 2.

    Moving along component 0 leaves component 2 unchanged, so the exact inverse is
    the negated field.
    """
    grid = identity_grid(size)
    disp = torch.zeros_like(grid)
    disp[..., 0] = amplitude * torch.sin(torch.pi * grid[..., 2])
    return disp


def test_inverse_consistency_compares_on_the_optimized_grid():
    # SyN passes a reverse warp that is already at the coarse grid (here 16x16x8),
    # while the image is much larger (96x96x48, i.e. shrink 6).
    size = (8, 16, 16)
    ref_disp = z_shear(size)
    image = SimpleNamespace(shape=(1, 1, 48, 96, 96))
    operator = InverseConsistencyOperator(ref_disp, image)

    loss_true_inverse = operator(-ref_disp).item()
    loss_zero = operator(torch.zeros_like(ref_disp)).item()

    # The exact inverse must score far better than doing nothing.
    assert loss_true_inverse < 0.05 * loss_zero, (loss_true_inverse, loss_zero)


def test_inverse_consistency_resizes_a_full_resolution_reference():
    # The previous behaviour (full-resolution reference, coarse candidate) still works.
    ref_disp = z_shear((16, 32, 32))
    operator = InverseConsistencyOperator(ref_disp, SimpleNamespace(shape=(1, 1, 16, 32, 32)))
    coarse_inverse = -z_shear((8, 16, 16))
    assert operator(coarse_inverse).item() < 0.05 * operator(torch.zeros_like(coarse_inverse)).item()


def test_compose_midpoint_warps_applies_affine_linear_part():
    torch.manual_seed(0)
    size = (12, 14, 16)
    x = identity_grid(size)
    # Anisotropic affine like L395 (z stretched ~3.3x), with a translation.
    B = torch.tensor([[1.4424, -0.0662, 0.0228],
                      [0.0218, 1.4770, 0.1120],
                      [-0.2791, 0.0051, 3.3082]])
    affine = torch.cat([B, torch.tensor([[0.02], [-0.01], [0.05]])], dim=1)[None]
    # Forward field linear in position, so trilinear sampling of it is exact.
    C = 0.05 * torch.randn(3, 3)
    c = torch.tensor([0.01, -0.02, 0.03])
    u = x @ C.T + c
    # Smooth non-linear inverse half-warp.
    v = torch.stack([0.04 * torch.sin(torch.pi * x[..., 2]),
                     0.03 * torch.cos(torch.pi * x[..., 0]),
                     0.02 * torch.sin(torch.pi * x[..., 1])], dim=-1)

    got = compose_midpoint_warps(u, v, affine)
    expected = v @ B.T + (x + v) @ C.T + c

    # Ignore voxels whose sample point x + v leaves the domain (zero padding there).
    inside = ((x + v).abs() <= 1).all(dim=-1)
    error = (got - expected).norm(dim=-1)[inside]
    assert error.max().item() < 1e-5

    # The old composition (v + u(x+v)) is off by (B - I) v, i.e. clearly wrong here.
    old = v + (x + v) @ C.T + c
    assert (old - expected).norm(dim=-1)[inside].max().item() > 1e-2


def sgd_step(grad, lr=0.25, **params):
    """One WarpSGD step from a zero warp; returns the resulting displacement."""
    from fireants.registration.optimizers.sgd import WarpSGD
    warp = torch.nn.Parameter(torch.zeros_like(grad))
    optimizer = WarpSGD(warp, lr=lr, compose_n=1, **params)
    warp.grad = grad.clone()
    optimizer.step()
    return warp.data


def voxel_lengths(disp):
    """Displacement length in voxels of the grid it lives on (component i <-> axis n_dims-1-i)."""
    spatial = disp.shape[1:-1]
    per_unit = torch.tensor([(n - 1) / 2 for n in reversed(spatial)])
    return (disp * per_unit).norm(dim=-1)


def two_point_gradient(size, strong, weak):
    grad = torch.zeros(1, *size, 3)
    grad[0, 2, 3, 4] = torch.tensor(strong)
    grad[0, 5, 6, 7] = torch.tensor(weak)
    return grad


def test_global_max_normalization_matches_ants_step_rule():
    size = (9, 11, 13)  # anisotropic grid
    grad = two_point_gradient(size, strong=[3e-3, -1e-3, 2e-3], weak=[3e-5, -1e-5, 2e-5])
    disp = sgd_step(grad, step_normalization="global_max")
    lengths = voxel_lengths(disp)

    # Largest update moves exactly lr voxels; the 100:1 force ratio is kept.
    assert lengths.max().item() == pytest.approx(0.25, rel=1e-5)
    assert (lengths[0, 2, 3, 4] / lengths[0, 5, 6, 7]).item() == pytest.approx(100.0, rel=1e-4)
    # Descent direction: displacement opposes the loss gradient.
    assert (disp[0, 2, 3, 4] * grad[0, 2, 3, 4]).sum().item() < 0

    # The rule is invariant to the overall gradient scale (ANTs normalizes it away).
    disp_scaled = sgd_step(grad * 1e-4, step_normalization="global_max")
    assert torch.allclose(disp_scaled, disp, atol=1e-7)


def test_global_max_normalization_uses_per_axis_voxel_size():
    # A pure force along component 2 (the first spatial axis, 9 voxels):
    # 0.25 voxels there is 0.25 * 2 / (9 - 1) normalized units.
    size = (9, 31, 31)
    grad = torch.zeros(1, *size, 3)
    grad[0, 4, 15, 15, 2] = 1e-3
    disp = sgd_step(grad, step_normalization="global_max")
    assert disp[0, 4, 15, 15, 2].item() == pytest.approx(-0.25 * 2 / 8, rel=1e-5)


def test_per_voxel_normalization_flattens_force_ratio():
    # Documents the default behaviour the ANTs rule replaces: with scaledown=True
    # every non-zero voxel takes the same step, so a 100:1 force ratio is lost.
    size = (9, 11, 13)
    grad = two_point_gradient(size, strong=[3e-3, -1e-3, 2e-3], weak=[3e-5, -1e-5, 2e-5])
    disp = sgd_step(grad, scaledown=True)
    ratio = (disp[0, 2, 3, 4].norm() / disp[0, 5, 6, 7].norm()).item()
    assert ratio == pytest.approx(1.0, rel=1e-3)


def test_global_max_rejects_scaledown():
    with pytest.raises(ValueError):
        sgd_step(torch.zeros(1, 4, 4, 4, 3), step_normalization="global_max", scaledown=True)


@pytest.mark.parametrize("smooth_nr, expect_force", [(1e-5, True), (0.0, False)])
def test_cc_force_on_fixed_image_where_moving_is_blank(smooth_nr, expect_force):
    # Where the moving image is blank there is no information, so ANTs CC exerts no
    # force. With equal numerator/denominator epsilons the FireANTs local score
    # becomes 1 / (var_fixed + 1), which rewards blurring the fixed image (a spurious
    # reverse-warp force in SyN). Setting smooth_nr = 0 removes it.
    from fireants.losses.cc import LocalNormalizedCrossCorrelationLoss
    torch.manual_seed(0)
    fixed = torch.rand(1, 1, 16, 16, 16).requires_grad_(True)
    moving = torch.zeros(1, 1, 16, 16, 16)
    loss_fn = LocalNormalizedCrossCorrelationLoss(kernel_type="rectangular", spatial_dims=3, kernel_size=9,
                                                  reduction="mean", smooth_nr=smooth_nr)
    loss_fn(moving, fixed).backward()
    force = fixed.grad.abs().max().item()
    assert (force > 1e-6) == expect_force, force


# Shrink factors from the L395 ANTs teacher log (main.log, SyN stage), ITK order x, y, z.
L395_FIXED_SPACING_XYZ = (0.5964024861653645, 0.5964024861653645, 2.0)
L395_ANTS_SHRINK_XYZ = {12: [12, 12, 4], 8: [8, 8, 2], 4: [4, 4, 1], 2: [2, 2, 1], 1: [1, 1, 1]}


@pytest.mark.parametrize("scale", sorted(L395_ANTS_SHRINK_XYZ))
def test_ants_shrink_factors_match_teacher_log(scale):
    from fireants.registration.abstract import ants_shrink_factors
    assert ants_shrink_factors(scale, list(L395_FIXED_SPACING_XYZ)) == L395_ANTS_SHRINK_XYZ[scale]


def test_level_size_matches_ants_warp_grids():
    # ANTs saved low-resolution warps of 62x62x54 (shrink 12) and 93x93x108 (shrink 8)
    # for the 750x750x216 fixed image. Tensor order is z, y, x.
    from fireants.registration.abstract import AbstractRegistration
    spacing = torch.diag(torch.tensor([*L395_FIXED_SPACING_XYZ, 1.0]))[None]
    images = SimpleNamespace(shape=(1, 1, 216, 750, 750), px2phy=spacing)
    level = SimpleNamespace(per_axis_shrink=True)
    assert AbstractRegistration._level_size(level, images, 12) == [54, 62, 62]
    assert AbstractRegistration._level_size(level, images, 8) == [108, 93, 93]
    # Default mode keeps the old isotropic shrink with its 32-voxel floor.
    level.per_axis_shrink = False
    assert AbstractRegistration._level_size(level, images, 12) == [32, 62, 62]


def test_ants_shrink_factors_reject_fractional_scales():
    from fireants.registration.abstract import ants_shrink_factors
    with pytest.raises(ValueError):
        ants_shrink_factors(1.5, [1.0, 1.0, 2.0])


def test_greedy_runs_with_per_axis_shrink_on_anisotropic_images():
    import numpy as np
    import SimpleITK as sitk
    from fireants.io.image import Image, BatchedImages
    from fireants.registration.greedy import GreedyRegistration

    def blob_image(shift_vox):
        z, y, x = np.meshgrid(np.arange(16), np.arange(48), np.arange(48), indexing="ij")
        array = np.exp(-((x - 24 - shift_vox) ** 2 + (y - 24) ** 2) / 60.0 - (z - 8) ** 2 / 8.0).astype(np.float32)
        image = sitk.GetImageFromArray(array)
        image.SetSpacing((0.6, 0.6, 2.0))
        return BatchedImages([Image(image, device="cpu")])

    fixed, moving = blob_image(0), blob_image(2)
    reg = GreedyRegistration(scales=[4, 2], iterations=[5, 5], fixed_images=fixed, moving_images=moving,
                             loss_type="cc", cc_kernel_size=5, optimizer="SGD", optimizer_lr=0.25,
                             optimizer_params={"compose_n": 1, "step_normalization": "global_max"},
                             smooth_grad_sigma=6 ** 0.5, smooth_warp_sigma=0.1 ** 0.5,
                             per_axis_shrink=True, progress_bar=False)
    reg.optimize()
    # Final level shrink 2 on spacing (2.0, 0.6, 0.6) -> factors (1, 2, 2) -> grid 16 x 24 x 24.
    assert tuple(reg.warp.warp.shape[1:-1]) == (16, 24, 24)
    assert torch.isfinite(reg.warp.warp).all()
    assert reg.warp.warp.abs().max().item() > 0


def test_warp_inverse_uses_the_per_axis_pyramid(monkeypatch):
    """The SyN/Greedy export inverse must be optimized on the same per-axis grid as the warp it inverts."""
    import numpy as np
    import SimpleITK as sitk
    from fireants.io.image import Image, BatchedImages
    from fireants.registration.greedy import GreedyRegistration
    from fireants.utils.warputils import compositive_warp_inverse

    image = sitk.GetImageFromArray(np.random.default_rng(0).random((16, 48, 48)).astype(np.float32))
    image.SetSpacing((0.6, 0.6, 2.0))
    images = BatchedImages([Image(image, device="cpu")])
    grids = []
    original = GreedyRegistration.optimize

    def record(self, *args, **kwargs):
        out = original(self, *args, **kwargs)
        grids.append(tuple(self.warp.warp.shape[1:-1]))
        return out

    monkeypatch.setattr(GreedyRegistration, "optimize", record)
    disp = 0.01 * torch.randn(1, 16, 48, 48, 3)
    for per_axis in (True, False):
        compositive_warp_inverse(images, disp, scales=[2], iterations=[1], displacement=True,
                                 progress_bar=False, per_axis_shrink=per_axis)
    # shrink 2 on spacing (2.0, 0.6, 0.6): per axis (1, 2, 2) keeps all 16 planes; scalar shrink halves z too.
    assert grids[0] == (16, 24, 24)
    assert grids[1] != grids[0]


# --- Physical step frame (ANTs steps in fixed physical space) --------------------------------------------
# L395-like frame: moving normalized unit = 151 um in x/y but 58.5 um in z; fixed unit = 114 / 87 um.
MOVING_UM_PER_UNIT = torch.tensor([151.0, 151.0, 58.5])
FIXED_UM_PER_UNIT = torch.tensor([114.0, 114.0, 87.0])


def framed_optimizer(warp, physical_to_warp=None, lr=0.25):
    from fireants.registration.optimizers.sgd import WarpSGD
    optimizer = WarpSGD(warp, lr=lr, compose_n=1, step_normalization="global_max")
    if physical_to_warp is not None:
        optimizer.set_step_frame(physical_to_warp[None], torch.diag(FIXED_UM_PER_UNIT)[None])
    return optimizer


def test_physical_step_frame_moves_axes_equally_for_an_isotropic_force():
    # A physical force pulling equally along x and z (dL/d delta = (1, 0, 1) per um).
    # In stored (moving-normalized) coordinates its covector is S^-T (1, 0, 1).
    size = (9, 11, 13)
    S = torch.diag(1.0 / MOVING_UM_PER_UNIT)
    grad = torch.zeros(1, *size, 3)
    grad[0, 4, 5, 6] = torch.linalg.inv(S).T @ torch.tensor([1.0, 0.0, 1.0])
    warp = torch.nn.Parameter(torch.zeros_like(grad))
    optimizer = framed_optimizer(warp, S)
    warp.grad = grad.clone()
    optimizer.step()

    # Closed form: delta = -a (1, 0, 1) um, with a chosen so the step is lr voxels of the fixed grid:
    # voxels = ((13 - 1) / 2 * delta_x / 114, 0, (9 - 1) / 2 * delta_z / 87).
    a = 0.25 / ((6 / 114.0) ** 2 + (4 / 87.0) ** 2) ** 0.5
    expected = S @ torch.tensor([-a, 0.0, -a])
    assert torch.allclose(warp.data[0, 4, 5, 6], expected, rtol=1e-5, atol=0)
    physical = torch.linalg.inv(S) @ warp.data[0, 4, 5, 6]
    assert physical[0].item() == pytest.approx(physical[2].item(), rel=1e-5)

    # Without the frame the same force moves x (151/58.5)^2 = 6.7x further than z in physical space.
    warp_plain = torch.nn.Parameter(torch.zeros_like(grad))
    plain = framed_optimizer(warp_plain)
    warp_plain.grad = grad.clone()
    plain.step()
    physical_plain = torch.linalg.inv(S) @ warp_plain.data[0, 4, 5, 6]
    assert (physical_plain[0] / physical_plain[2]).item() == pytest.approx((151 / 58.5) ** 2, rel=1e-4)


def test_physical_step_frame_composes_at_the_fixed_grid_offset():
    # Old warp linear in fixed-normalized x: u(x) = C x. A uniform physical step delta gives stored update
    # S delta, and the old warp must be read at x + T_f^-1 delta (not at x + S delta).
    size = (9, 11, 13)
    x = identity_grid(size)
    C = torch.tensor([[0.02, 0.0, 0.01], [0.0, -0.03, 0.0], [0.015, 0.0, 0.025]])
    S = torch.diag(1.0 / MOVING_UM_PER_UNIT)
    warp = torch.nn.Parameter(x @ C.T)
    optimizer = framed_optimizer(warp, S)
    warp.grad = (torch.linalg.inv(S).T @ torch.tensor([1.0, -0.5, 2.0])).expand(1, *size, 3).clone()
    optimizer.step()

    delta = -(torch.tensor([1.0, -0.5, 2.0]))
    offset = delta / FIXED_UM_PER_UNIT
    offset_voxels = offset * torch.tensor([(13 - 1) / 2, (11 - 1) / 2, (9 - 1) / 2])
    scale = 0.25 / offset_voxels.norm()
    expected = (S @ delta) * scale + (x + offset * scale) @ C.T
    inside = torch.zeros(size, dtype=torch.bool)
    inside[1:-1, 1:-1, 1:-1] = True
    assert (warp.data[0] - expected[0]).norm(dim=-1)[inside].max().item() < 1e-5

    wrong = (S @ delta) * scale + (x + (S @ delta) * scale) @ C.T   # old: offset = stored update
    assert (wrong[0] - expected[0]).norm(dim=-1)[inside].max().item() > 1e-4


def test_set_step_frame_rejects_per_voxel_steps():
    from fireants.registration.optimizers.sgd import WarpSGD
    optimizer = WarpSGD(torch.nn.Parameter(torch.zeros(1, 4, 4, 4, 3)), lr=0.25, compose_n=1)
    with pytest.raises(ValueError):
        optimizer.set_step_frame(torch.eye(3)[None], torch.eye(3)[None])


def test_greedy_and_syn_set_the_physical_step_frame():
    import numpy as np
    import SimpleITK as sitk
    from fireants.io.image import Image, BatchedImages
    from fireants.registration.greedy import GreedyRegistration
    from fireants.registration.syn import SyNRegistration

    def image(size_xyz, spacing):
        img = sitk.GetImageFromArray(np.random.default_rng(0).random(size_xyz[::-1]).astype(np.float32))
        img.SetSpacing(spacing)
        return BatchedImages([Image(img, device="cpu")])

    fixed, moving = image((24, 24, 12), (0.6, 0.6, 2.0)), image((40, 40, 8), (0.33, 0.33, 3.0))
    affine = torch.eye(4)[None].clone()
    affine[0, :3, :3] = torch.tensor([[0.98, 0.05, 0.0], [-0.05, 0.98, 0.0], [0.0, 0.0, 0.9]])
    params = dict(scales=[2, 1], iterations=[1, 1], fixed_images=fixed, moving_images=moving, loss_type="cc",
                  cc_kernel_size=3, optimizer="SGD", optimizer_lr=0.25, init_affine=affine,
                  optimizer_params={"compose_n": 1, "step_normalization": "global_max"}, progress_bar=False)
    moving_phy2torch = torch.linalg.inv(moving.torch2phy[:, :3, :3])
    expected_fwd = moving_phy2torch @ affine[:, :3, :3]

    greedy = GreedyRegistration(**params)
    assert torch.allclose(greedy.warp.optimizer.physical_to_warp, expected_fwd, atol=1e-6)
    assert torch.allclose(greedy.warp.optimizer.fixed_torch2phy, fixed.torch2phy[:, :3, :3])

    syn = SyNRegistration(**params)
    assert torch.allclose(syn.fwd_warp.optimizer.physical_to_warp, expected_fwd, atol=1e-6)
    assert torch.allclose(syn.rev_warp.optimizer.physical_to_warp, torch.linalg.inv(fixed.torch2phy[:, :3, :3]), atol=1e-6)

    # Per-voxel optimizers are left alone.
    plain = GreedyRegistration(**{**params, "optimizer_params": {"compose_n": 1}})
    assert plain.warp.optimizer.physical_to_warp is None
