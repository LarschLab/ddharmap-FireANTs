import numpy as np
import pytest
import SimpleITK as sitk
import torch

from fireants.io.image import BatchedImages, Image
from fireants.losses.mi import GlobalMutualInformationLoss
from fireants.registration.affine import AffineRegistration


def _image_from_array(array, spacing=(1.0, 1.0, 1.0), origin=(0.0, 0.0, 0.0)):
    image = sitk.GetImageFromArray(np.asarray(array, dtype=np.float32))
    image.SetSpacing(tuple(float(value) for value in spacing))
    image.SetOrigin(tuple(float(value) for value in origin))
    return image


def _make_batch(array, spacing=(1.0, 1.0, 1.0), origin=(0.0, 0.0, 0.0)):
    return BatchedImages([Image(_image_from_array(array, spacing=spacing, origin=origin), device="cpu")])


def _cube(size=16):
    array = np.zeros((size, size, size), dtype=np.float32)
    array[5:11, 5:11, 5:11] = 1.0
    return array


def _gaussian(size=24, center=(0.0, 0.0, 0.0), sigma=4.0):
    coords = np.indices((size, size, size), dtype=np.float32)
    midpoint = (np.array((size, size, size), dtype=np.float32) - 1.0) / 2.0
    center_zyx = midpoint + np.array(center[::-1], dtype=np.float32)
    squared = sum((coords[axis] - center_zyx[axis]) ** 2 for axis in range(3))
    return np.exp(-squared / (2.0 * sigma * sigma)).astype(np.float32)


def _affine_tensor():
    return torch.tensor(
        [
            [
                [1.05, 0.02, -0.01, 2.0],
                [-0.03, 0.97, 0.04, -1.5],
                [0.01, -0.02, 1.02, 0.75],
            ]
        ],
        dtype=torch.float32,
    )


@pytest.mark.parametrize("around_center", [True, False])
def test_affine_init_round_trips_through_public_matrix(around_center):
    fixed = _make_batch(_cube(), spacing=(1.0, 1.2, 1.5), origin=(3.0, -2.0, 5.0))
    moving = _make_batch(_cube(), spacing=(0.9, 1.1, 1.4), origin=(-4.0, 1.0, -3.0))
    initial = _affine_tensor()

    reg = AffineRegistration(
        scales=[1],
        iterations=[0],
        fixed_images=fixed,
        moving_images=moving,
        loss_type="mse",
        optimizer="SGD",
        optimizer_lr=0.001,
        around_center=around_center,
        init_rigid=initial.clone(),
    )

    assert torch.allclose(reg.get_affine_matrix(homogenous=False), initial, atol=1e-6)


def test_affine_init_does_not_mutate_tensor_input():
    fixed = _make_batch(_cube(), spacing=(1.0, 1.2, 1.5), origin=(3.0, -2.0, 5.0))
    moving = _make_batch(_cube(), spacing=(0.9, 1.1, 1.4), origin=(-4.0, 1.0, -3.0))
    initial = _affine_tensor()
    original_initial = initial.clone()

    AffineRegistration(
        scales=[1],
        iterations=[0],
        fixed_images=fixed,
        moving_images=moving,
        loss_type="mse",
        optimizer="SGD",
        optimizer_lr=0.001,
        around_center=True,
        init_rigid=initial,
    )

    assert torch.allclose(initial, original_initial, atol=0.0)


@pytest.mark.parametrize("around_center", [True, False])
def test_identity_affine_is_stable_for_center_modes(around_center):
    fixed = _make_batch(_cube(), spacing=(1.0, 1.2, 1.5), origin=(3.0, -2.0, 5.0))
    moving = _make_batch(_cube(), spacing=(1.0, 1.2, 1.5), origin=(3.0, -2.0, 5.0))

    reg = AffineRegistration(
        scales=[1],
        iterations=[0],
        fixed_images=fixed,
        moving_images=moving,
        loss_type="mse",
        optimizer="SGD",
        optimizer_lr=0.001,
        around_center=around_center,
    )

    expected = torch.eye(3, 4, dtype=torch.float32).unsqueeze(0)
    assert torch.allclose(reg.get_affine_matrix(homogenous=False), expected, atol=1e-6)


def test_physical_affine_to_torch_warp_matches_image_metadata_composition():
    fixed = _make_batch(_cube(), spacing=(1.0, 1.2, 1.5), origin=(3.0, -2.0, 5.0))
    moving = _make_batch(_cube(), spacing=(0.9, 1.1, 1.4), origin=(-4.0, 1.0, -3.0))
    initial = _affine_tensor()

    reg = AffineRegistration(
        scales=[1],
        iterations=[0],
        fixed_images=fixed,
        moving_images=moving,
        loss_type="mse",
        optimizer="SGD",
        optimizer_lr=0.001,
        around_center=True,
        init_rigid=initial.clone(),
    )

    expected = moving.get_phy2torch() @ reg.get_affine_matrix() @ fixed.get_torch2phy()
    actual = reg.get_warp_parameters(fixed, moving)["affine"]

    assert torch.allclose(actual, expected[:, :-1], atol=1e-6)


@pytest.mark.parametrize("around_center", [True, False])
def test_zero_iteration_optimize_preserves_initial_affine(around_center):
    fixed = _make_batch(_cube(), spacing=(1.0, 1.2, 1.5), origin=(3.0, -2.0, 5.0))
    moving = _make_batch(_cube(), spacing=(0.9, 1.1, 1.4), origin=(-4.0, 1.0, -3.0))
    initial = _affine_tensor()
    reg = AffineRegistration(
        scales=[1],
        iterations=[0],
        fixed_images=fixed,
        moving_images=moving,
        loss_type="mse",
        optimizer="SGD",
        optimizer_lr=0.001,
        around_center=around_center,
        init_rigid=initial.clone(),
    )

    reg.optimize()

    assert torch.allclose(reg.get_affine_matrix(homogenous=False), initial, atol=1e-6)


def test_one_step_affine_optimization_updates_parameters_on_shifted_gaussians():
    fixed = _make_batch(_gaussian(center=(0.0, 0.0, 0.0)))
    moving = _make_batch(_gaussian(center=(2.0, -1.5, 1.0)))
    reg = AffineRegistration(
        scales=[1],
        iterations=[1],
        fixed_images=fixed,
        moving_images=moving,
        loss_type="mse",
        optimizer="SGD",
        optimizer_lr=0.1,
        around_center=True,
    )
    before = reg.get_affine_matrix(homogenous=False).detach().clone()

    reg.optimize()

    after = reg.get_affine_matrix(homogenous=False).detach()
    assert torch.isfinite(after).all()
    assert torch.max(torch.abs(after - before)).item() > 1e-8


@pytest.mark.parametrize("around_center", [True, False])
def test_one_step_affine_optimization_does_not_increase_mse_on_shifted_gaussians(around_center):
    fixed = _make_batch(_gaussian(center=(0.0, 0.0, 0.0)))
    moving = _make_batch(_gaussian(center=(2.0, -1.5, 1.0)))
    reg = AffineRegistration(
        scales=[1],
        iterations=[1],
        fixed_images=fixed,
        moving_images=moving,
        loss_type="mse",
        optimizer="SGD",
        optimizer_lr=0.1,
        around_center=around_center,
        progress_bar=False,
    )
    before = reg.loss_fn(reg.evaluate(fixed, moving), fixed()).item()

    reg.optimize()

    after = reg.loss_fn(reg.evaluate(fixed, moving), fixed()).item()
    assert after <= before


def test_mi_regular_sampling_fraction_keeps_gradients():
    pred = torch.linspace(0, 1, 16, dtype=torch.float32).reshape(1, 1, 4, 4).requires_grad_(True)
    target = torch.flip(pred.detach(), dims=(-1,))
    loss_fn = GlobalMutualInformationLoss(
        num_bins=8,
        sampling_fraction=0.25,
        sampling_strategy="regular",
    )

    loss = loss_fn(pred, target)
    loss.backward()

    assert torch.isfinite(loss)
    assert pred.grad is not None
    assert torch.isfinite(pred.grad).all()
