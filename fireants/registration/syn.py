# Copyright (c) 2026 Rohit Jena. All rights reserved.
# 
# This file is part of FireANTs, distributed under the terms of
# the FireANTs License version 1.0. A copy of the license can be found
# in the LICENSE file at the root of this repository.
#
# IMPORTANT: This code is part of FireANTs and its use, reproduction, or
# distribution must comply with the full license terms, including:
# - Maintaining all copyright notices and bibliography references
# - Using only approved (re)-distribution channels 
# - Proper attribution in derivative works
#
# For full license details, see: https://github.com/rohitrango/FireANTs/blob/main/LICENSE 


from tqdm import tqdm
import numpy as np
from typing import List, Optional, Union, Callable
import torch
from torch import nn
from fireants.io.image import BatchedImages, FakeBatchedImages
from torch.optim import SGD, Adam
from torch.nn import functional as F
from fireants.registration.abstract import AbstractRegistration, set_physical_step_frame
from fireants.registration.deformation.compositive import CompositiveWarp
from fireants.registration.deformation.svf import StationaryVelocity
from fireants.losses.cc import gaussian_1d, separable_filtering
from fireants.utils.imageutils import downsample
from fireants.utils.warputils import compositive_warp_inverse
from fireants.interpolator import fireants_interpolator
from fireants.interpolator.grid_sample import device_aware_interpolate
from fireants.registration.deformablemixin import DeformableMixin


def compose_midpoint_warps(fwd_disp: torch.Tensor, rev_inv_disp: torch.Tensor, affine_map: torch.Tensor) -> torch.Tensor:
    """Compose SyN's two half-warps into one fixed-to-moving displacement.

    During optimization the moving image is sampled at ``a(x) + u(x)`` (``u`` in
    normalized *moving* coordinates, added after the initial affine ``a(x) = Bx + b``)
    and the fixed image at ``x + r(x)`` (normalized *fixed* coordinates). With
    ``v = (Id + r)^-1 - Id``, the fixed-to-moving map is
    ``a(x + v(x)) + u(x + v(x)) = a(x) + B v(x) + u(x + v(x))``.
    The affine's linear part must act on ``v``; adding ``v`` directly is only
    correct when ``B`` is the identity.

    Args:
        fwd_disp: forward displacement ``u``, shape ``[N, *spatial, dims]``.
        rev_inv_disp: inverse of the reverse displacement ``v``, same shape.
        affine_map: normalized initial affine ``[N, dims, dims+1]``; only ``B`` is used,
            the translation stays in the base sampling grid.

    Returns:
        Displacement ``B v + u(x + v)`` to be added to ``a(x)``, shape of ``fwd_disp``.
    """
    linear = affine_map[:, :, :-1]
    mapped_inverse = torch.einsum('bij,b...j->b...i', linear, rev_inv_disp)
    sampled_forward = fireants_interpolator.warp_composer(fwd_disp, None, rev_inv_disp, align_corners=True)
    return mapped_inverse + sampled_forward


class SyNRegistration(AbstractRegistration, DeformableMixin):
    """Symmetric Normalization (SyN) registration class for non-linear image alignment.

    This class implements symmetric diffeomorphic registration between fixed and moving images.
    Unlike greedy registration, SyN optimizes two deformation fields simultaneously to map
    both images to a common midpoint space, ensuring inverse consistency. The final
    transformation is composed of these bidirectional warps.

    Args:
        scales (List[int]): Downsampling factors for multi-resolution optimization.
            Must be in descending order (e.g. [4,2,1]).
        iterations (List[float]): Number of iterations to perform at each scale.
            Must be same length as scales.
        fixed_images (BatchedImages): Fixed/reference images to register to.
        moving_images (BatchedImages): Moving images to be registered.
        loss_type (str, optional): Similarity metric to use. Defaults to "cc".
        deformation_type (str, optional): Type of deformation model - 'geodesic' or 'compositive'. 
            Defaults to 'compositive'.
        optimizer (str, optional): Optimization algorithm - 'SGD' or 'Adam'. Defaults to 'Adam'.
        optimizer_params (dict, optional): Additional parameters for optimizer. Defaults to {}.
        optimizer_lr (float, optional): Learning rate for optimizer. Defaults to 0.1.
        integrator_n (Union[str, int], optional): Number of integration steps for geodesic shooting.
            Only used if deformation_type='geodesic'. Defaults to 10.
        mi_kernel_type (str, optional): Kernel type for MI loss. Defaults to 'gaussian'.
        cc_kernel_type (str, optional): Kernel type for CC loss. Defaults to 'rectangular'.
        smooth_warp_sigma (float, optional): Gaussian smoothing sigma for warp field. Defaults to 0.25.
        smooth_grad_sigma (float, optional): Gaussian smoothing sigma for gradient field. Defaults to 1.0.
        reduction (str, optional): Loss reduction method - 'mean' or 'sum'. Defaults to 'sum'.
        cc_kernel_size (float, optional): Kernel size for CC loss. Defaults to 3.
        loss_params (dict, optional): Additional parameters for loss function. Defaults to {}.
        tolerance (float, optional): Convergence tolerance. Defaults to 1e-6.
        max_tolerance_iters (int, optional): Max iterations for convergence check. Defaults to 10.
        init_affine (Optional[torch.Tensor], optional): Initial affine transformation. Defaults to None.
        warp_reg (Optional[Union[Callable, nn.Module]], optional): Regularization on warp field. Defaults to None.
        displacement_reg (Optional[Union[Callable, nn.Module]], optional): Regularization on displacement field.
            Defaults to None.
        blur (bool, optional): Whether to blur images during downsampling. Defaults to True.
        custom_loss (nn.Module, optional): Custom loss module. Defaults to None.

    Attributes:
        fwd_warp: Forward deformation model (StationaryVelocity or CompositiveWarp)
        rev_warp: Reverse deformation model (StationaryVelocity or CompositiveWarp)
        affine (torch.Tensor): Initial affine transformation matrix
        smooth_warp_sigma (float): Smoothing sigma for warp field
    """
    def __init__(self, scales: List[float], iterations: List[int], 
                fixed_images: BatchedImages, moving_images: BatchedImages,
                loss_type: str = "cc",
                deformation_type: str = 'compositive',
                optimizer: str = 'Adam', optimizer_params: dict = {},
                optimizer_lr: float = 0.1, 
                integrator_n: Union[str, int] = 10,
                mi_kernel_type: str = 'gaussian', cc_kernel_type: str = 'rectangular',
                smooth_warp_sigma: float = 0.5,
                smooth_grad_sigma: float = 1.0,
                reduction: str = 'mean',
                cc_kernel_size: float = 7,
                loss_params: dict = {},
                tolerance: float = 1e-6, max_tolerance_iters: int = 10,
                init_affine: Optional[torch.Tensor] = None,
                warp_reg: Optional[Union[Callable, nn.Module]] = None,
                displacement_reg: Optional[Union[Callable, nn.Module]] = None,
                blur: bool = True,
                custom_loss: nn.Module = None,
                record_diagnostics: bool = False,
                **kwargs) -> None:
        # initialize abstract registration
        # nn.Module.__init__(self)
        super().__init__(scales=scales, iterations=iterations, fixed_images=fixed_images, moving_images=moving_images, reduction=reduction,
                         loss_params=loss_params,
                         loss_type=loss_type, mi_kernel_type=mi_kernel_type, cc_kernel_type=cc_kernel_type, custom_loss=custom_loss, cc_kernel_size=cc_kernel_size,
                         tolerance=tolerance, max_tolerance_iters=max_tolerance_iters, **kwargs)
        self.dims = fixed_images.dims
        self.blur = blur
        self.reduction = reduction
        # specify regularizations
        self.warp_reg = warp_reg
        self.displacement_reg = displacement_reg
        self.record_diagnostics = bool(record_diagnostics)
        self.update_diagnostics = []


        if deformation_type == 'geodesic':
            fwd_warp = StationaryVelocity(fixed_images, moving_images, integrator_n=integrator_n, dtype=self.dtype,
                                        optimizer=optimizer, optimizer_lr=optimizer_lr, optimizer_params=optimizer_params,
                                        smoothing_grad_sigma=smooth_grad_sigma)
            rev_warp = StationaryVelocity(fixed_images, moving_images, integrator_n=integrator_n, dtype=self.dtype,
                                        optimizer=optimizer, optimizer_lr=optimizer_lr, optimizer_params=optimizer_params,
                                        smoothing_grad_sigma=smooth_grad_sigma)
        elif deformation_type == 'compositive':
            fwd_warp = CompositiveWarp(fixed_images, moving_images, optimizer=optimizer, optimizer_lr=optimizer_lr, optimizer_params=optimizer_params, \
                dtype=self.dtype,
                                   smoothing_grad_sigma=smooth_grad_sigma, smoothing_warp_sigma=smooth_warp_sigma)
            rev_warp = CompositiveWarp(fixed_images, moving_images, optimizer=optimizer, optimizer_lr=optimizer_lr, optimizer_params=optimizer_params, \
                dtype=self.dtype,
                                   smoothing_grad_sigma=smooth_grad_sigma, smoothing_warp_sigma=smooth_warp_sigma)
            smooth_warp_sigma = 0  # this work is delegated to compositive warp
        else:
            raise ValueError('Invalid deformation type: {}'.format(deformation_type))
        self.fwd_warp = fwd_warp
        self.rev_warp = rev_warp
        self.smooth_warp_sigma = smooth_warp_sigma   # in voxels
        # initialize affine
        if init_affine is None:
            init_affine = torch.eye(self.dims+1, device=fixed_images.device).unsqueeze(0).repeat(fixed_images.size(), 1, 1)  # [N, D+1, D+1]
        B, D1, D2 = init_affine.shape
        if D1 == self.dims+1 and D2 == self.dims+1:
            self.affine = init_affine.detach().to(self.dtype)
        elif D1 == self.dims and D2 == self.dims+1:
            # attach row to affine
            row = torch.zeros(self.opt_size, 1, self.dims+1, device=fixed_images.device)
            row[:, 0, -1] = 1.0
            self.affine = torch.cat([init_affine.detach(), row], dim=1).to(self.dtype)
        else:
            raise ValueError('Invalid initial affine shape: {}'.format(init_affine.shape))
        # forward warp: moving coordinates after the affine; reverse warp: fixed coordinates
        set_physical_step_frame(self.fwd_warp, fixed_images, moving_images, self.affine)
        set_physical_step_frame(self.rev_warp, fixed_images, fixed_images)


    def get_warp_parameters(
        self,
        fixed_images: Union[BatchedImages, FakeBatchedImages],
        moving_images: Union[BatchedImages, FakeBatchedImages],
        shape=None,
        displacement=False,
        interpolation_device: Optional[torch.device] = None,
    ):
        """Get transformed coordinates for warping the moving image.

        Computes the coordinate transformation from fixed to moving image space
        by composing the forward and inverse warps through the midpoint space.
        Includes initial affine transformation.

        Args:
            fixed_images (BatchedImages): Fixed reference images
            moving_images (BatchedImages): Moving images to be transformed
            shape (Optional[tuple]): Output shape for coordinate grid.
                Defaults to fixed image shape.
            displacement (bool, optional): Whether to return displacement field instead of
                transformed coordinates. Defaults to False.

        Returns:
            torch.Tensor: If displacement=False, transformed coordinates in normalized [-1,1] space
                Shape: [N, H, W, [D], dims]
                If displacement=True, displacement field in normalized [-1,1] space
                Shape: [N, H, W, [D], dims]
        """
        fixed_arrays = fixed_images()
        working_device = interpolation_device or fixed_arrays.device
        if interpolation_device is not None:
            fixed_arrays = fixed_arrays.to(interpolation_device)
            fixed_images_for_inverse = FakeBatchedImages(fixed_arrays, fixed_images)
        else:
            fixed_images_for_inverse = fixed_images

        if shape is None:
            shape = fixed_images.shape
        else:
            shape = [fixed_arrays.shape[0], 1] + list(shape) 

        fixed_t2p = fixed_images.get_torch2phy().to(device=working_device, dtype=self.dtype)
        moving_p2t = moving_images.get_phy2torch().to(device=working_device, dtype=self.dtype)
        # fixed_size = fixed_arrays.shape[2:]
        # save init transform
        # init_grid = torch.eye(self.dims, self.dims+1).to(fixed_images.device, self.dtype).unsqueeze(0).repeat(fixed_images.size(), 1, 1)  # [N, dims, dims+1]
        affine = self.affine.to(device=working_device, dtype=self.dtype)
        affine_map_init = (torch.matmul(moving_p2t, torch.matmul(affine, fixed_t2p))[:, :-1]).contiguous().to(self.dtype)
        # fixed_image_vgrid  = F.affine_grid(init_grid, fixed_arrays.shape, align_corners=True)
        # get warps
        fwd_warp_field = self.fwd_warp.get_warp().to(working_device)  # [N, HWD, 3]
        if tuple(fwd_warp_field.shape[1:-1]) != tuple(shape[2:]):
            # interpolate this
            fwd_warp_field = device_aware_interpolate(
                fwd_warp_field.permute(*self.fwd_warp.permute_vtoimg),
                size=shape[2:],
                mode="trilinear",
                align_corners=True,
            ).permute(*self.fwd_warp.permute_imgtov)

        # compute inverse of rev_warp with the size of `fixed_images`
        rev_warp_field = self.rev_warp.get_warp().to(working_device)
        rev_inv_warp_field = compositive_warp_inverse(fixed_images_for_inverse, rev_warp_field, displacement=True, scales=self.scales, iterations=self.iterations,
                                                       per_axis_shrink=self.per_axis_shrink)
        if tuple(rev_inv_warp_field.shape[1:-1]) != tuple(shape[2:]):
            rev_inv_warp_field = device_aware_interpolate(
                rev_inv_warp_field.permute(*self.rev_warp.permute_vtoimg),
                size=shape[2:],
                mode="trilinear",
                align_corners=True,
            ).permute(*self.rev_warp.permute_imgtov)

        # # smooth them out
        if self.smooth_warp_sigma > 0:
            warp_gaussian = [gaussian_1d(s, truncated=2) for s in (torch.zeros(self.dims, device=working_device, dtype=self.dtype) + self.smooth_warp_sigma)]
            fwd_warp_field = separable_filtering(fwd_warp_field.permute(*self.fwd_warp.permute_vtoimg), warp_gaussian).permute(*self.fwd_warp.permute_imgtov)
            rev_inv_warp_field = separable_filtering(rev_inv_warp_field.permute(*self.rev_warp.permute_vtoimg), warp_gaussian).permute(*self.rev_warp.permute_imgtov)
        composed_warp = compose_midpoint_warps(fwd_warp_field, rev_inv_warp_field, affine_map_init)
        return {
            'affine': affine_map_init,
            'grid': composed_warp,
        }

    def get_inverse_warp_parameters(self, fixed_images: Union[BatchedImages, FakeBatchedImages], moving_images: Union[BatchedImages, FakeBatchedImages], shape=None):
        raise NotImplementedError('Inverse warp not implemented for SyN registration')

    def optimize(self):
        """Optimize the symmetric deformation parameters.

        Performs multi-resolution optimization of both forward and reverse deformation fields
        using the configured similarity metric and optimizer. The deformation fields map
        both images to a common midpoint space. The fields are optionally smoothed at each
        iteration.

        Args:
            None

        Returns:
            None

        Note:
            The optimization alternates between updating the forward and reverse warps.
            The final transformation is composed of these bidirectional warps through
            the midpoint space.
        """
        fixed_arrays = self.fixed_images()
        moving_arrays = self.moving_images()
        fixed_t2p = self.fixed_images.get_torch2phy().to(self.dtype)
        moving_p2t = self.moving_images.get_phy2torch().to(self.dtype)
        fixed_size = fixed_arrays.shape[2:]

        # save initial affine transform to initialize grid for the fixed image and moving image
        init_grid = torch.eye(self.dims, self.dims+1).to(self.fixed_images.device, self.dtype).unsqueeze(0).repeat(self.fixed_images.size(), 1, 1)  # [N, dims, dims+1]
        affine_map_init = (torch.matmul(moving_p2t, torch.matmul(self.affine, fixed_t2p))[:, :-1]).contiguous().to(self.dtype)

        # to save transformed images
        transformed_images = []
        # gaussian filter for smoothing the velocity field
        if self.smooth_warp_sigma > 0:
            warp_gaussian = [gaussian_1d(s, truncated=2) for s in (torch.zeros(self.dims, device=fixed_arrays.device, dtype=self.dtype) + self.smooth_warp_sigma)]
        # multi-scale optimization
        self._emit_progress(event="stage_start", stage="SyN", total_iterations=sum(self.iterations))
        for scale_index, (scale, iters) in enumerate(zip(self.scales, self.iterations)):
            self.convergence_monitor.reset()
            self._emit_progress(event="scale_start", stage="SyN", scale=scale, iterations=iters)
            # notify loss function of scale change if it supports it
            if hasattr(self.loss_fn, 'set_current_scale_and_iterations'):
                self.loss_fn.set_current_scale_and_iterations(scale, iters)
            # resize images 
            size_down = self._level_size(self.fixed_images, scale)
            if self.blur and scale > 1:
                gaussians = self._gaussians_for_scale(
                    scale_index,
                    fixed_size,
                    size_down,
                    device=fixed_arrays.device,
                    dtype=fixed_arrays.dtype,
                )
                fixed_image_down = self._downsample_image_and_mask(
                    fixed_arrays,
                    size=size_down,
                    mode=self.fixed_images.interpolate_mode,
                    gaussians=gaussians,
                    align_corners=True,
                )
                moving_image_blur = self._smooth_image_not_mask(moving_arrays, gaussians) if gaussians is not None else moving_arrays
            else:
                fixed_image_down = device_aware_interpolate(
                    fixed_arrays, size=size_down, mode=self.fixed_images.interpolate_mode, align_corners=True
                )
                moving_image_blur = moving_arrays

            #### Set size for warp field
            self.fwd_warp.set_size(size_down)
            self.rev_warp.set_size(size_down)

            # Get coordinates to transform
            # fixed_image_affinecoords = F.affine_grid(affine_map_init, fixed_image_down.shape, align_corners=True)
            #### Optimize
            pbar = tqdm(range(iters)) if self.progress_bar else range(iters)
            if self.reduction == 'mean':
                scale_factor = 1
            else:
                scale_factor = np.prod(fixed_image_down.shape)
            for i in pbar:
                # set zero grads
                self.fwd_warp.set_zero_grad()
                self.rev_warp.set_zero_grad()
                # get warp fields and smooth them
                fwd_warp_field = self.fwd_warp.get_warp()  # [N, HWD, 3]
                rev_warp_field = self.rev_warp.get_warp()
                # smooth if required
                if self.smooth_warp_sigma > 0:
                    fwd_warp_field = separable_filtering(fwd_warp_field.permute(*self.fwd_warp.permute_vtoimg), warp_gaussian).permute(*self.fwd_warp.permute_imgtov)
                    rev_warp_field = separable_filtering(rev_warp_field.permute(*self.rev_warp.permute_vtoimg), warp_gaussian).permute(*self.rev_warp.permute_imgtov)
                # moved and fixed coords
                # warp the "moving image" to moved_image_warp and fixed to "fixed image warp"
                moved_image_warp = fireants_interpolator(moving_image_blur, affine=affine_map_init, grid=fwd_warp_field.contiguous(), mode='bilinear', align_corners=True, is_displacement=True)
                # reverse warp
                fixed_image_warp = fireants_interpolator(fixed_image_down, affine=None, grid=rev_warp_field.contiguous(), mode='bilinear', align_corners=True, is_displacement=True)
                # compute loss
                loss = self.loss_fn(moved_image_warp, fixed_image_warp) 
                # add regularization
                if self.warp_reg is not None:
                    # TODO: have to get the moved and fixed coords
                    moved_coords = fwd_warp_field + F.affine_grid(affine_map_init, fixed_image_down.shape, align_corners=True)
                    fixed_coords = rev_warp_field + F.affine_grid(init_grid, fixed_image_down.shape, align_corners=True)
                    loss = loss + self.warp_reg(moved_coords) + self.warp_reg(fixed_coords)
                if self.displacement_reg is not None:
                    loss = loss + self.displacement_reg(fwd_warp_field) + self.displacement_reg(rev_warp_field)
                # backward
                self._ensure_finite_tensor(loss, "SyN", scale, i + 1, "loss")
                loss.backward()
                diagnostic_before = None
                if self.record_diagnostics:
                    diagnostic_before = {
                        "scale": float(scale),
                        "iteration": int(i + 1),
                        "loss": float((loss.detach() / scale_factor).cpu().item()),
                        "forward_grad_l2": float(torch.linalg.vector_norm(self.fwd_warp.warp.grad.detach().float()).cpu().item())
                        if self.fwd_warp.warp.grad is not None
                        else 0.0,
                        "reverse_grad_l2": float(torch.linalg.vector_norm(self.rev_warp.warp.grad.detach().float()).cpu().item())
                        if self.rev_warp.warp.grad is not None
                        else 0.0,
                        "forward_warp_l2_before": float(torch.linalg.vector_norm(self.fwd_warp.warp.detach().float()).cpu().item()),
                        "reverse_warp_l2_before": float(torch.linalg.vector_norm(self.rev_warp.warp.detach().float()).cpu().item()),
                        "forward_warp_before": self.fwd_warp.warp.detach().clone(),
                        "reverse_warp_before": self.rev_warp.warp.detach().clone(),
                    }
                if self.progress_bar:
                    pbar.set_description("scale: {}, iter: {}/{}, loss: {:4f}".format(scale, i, iters, loss.item()/scale_factor))
                # optimize the deformations
                self.fwd_warp.step(loss)
                self.rev_warp.step(loss)
                if diagnostic_before is not None:
                    fwd_before = diagnostic_before.pop("forward_warp_before")
                    rev_before = diagnostic_before.pop("reverse_warp_before")
                    fwd_after = self.fwd_warp.warp.detach()
                    rev_after = self.rev_warp.warp.detach()
                    diagnostic_before.update(
                        {
                            "forward_update_l2": float(torch.linalg.vector_norm((fwd_after - fwd_before).float()).cpu().item()),
                            "reverse_update_l2": float(torch.linalg.vector_norm((rev_after - rev_before).float()).cpu().item()),
                            "forward_warp_l2_after": float(torch.linalg.vector_norm(fwd_after.float()).cpu().item()),
                            "reverse_warp_l2_after": float(torch.linalg.vector_norm(rev_after.float()).cpu().item()),
                        }
                    )
                    self.update_diagnostics.append(diagnostic_before)
                self._ensure_finite_tensor(self.fwd_warp.get_warp(), "SyN", scale, i + 1, "forward warp")
                self._ensure_finite_tensor(self.rev_warp.get_warp(), "SyN", scale, i + 1, "reverse warp")
                cur_loss = loss.item()
                if self.convergence_monitor.converged(cur_loss):
                    self._emit_progress(event="iteration", stage="SyN", scale=scale, iteration=i + 1, iterations=iters, loss=cur_loss / scale_factor, converged=True)
                    break
                self._emit_progress(event="iteration", stage="SyN", scale=scale, iteration=i + 1, iterations=iters, loss=cur_loss / scale_factor, converged=False)
            self._emit_progress(event="scale_complete", stage="SyN", scale=scale, iterations=iters)
        self._emit_progress(event="stage_complete", stage="SyN")



if __name__ == '__main__':
    from fireants.io.image import Image
    from fireants.utils.util import get_gpu_memory
    from time import time
    from fireants.registration.affine import AffineRegistration
    import gc
    import os

    for img_dtype in [torch.bfloat16, torch.float32]:
        # Record starting memory
        start_mem = get_gpu_memory(clear=True)
        # print(f"Starting memory for {img_dtype}: {start_mem} MB")
        path = os.environ['DATAPATH_R']
        img1 = Image.load_file(f'{path}/BRATS2021/training/BraTS2021_00598/BraTS2021_00598_t1.nii.gz', dtype=img_dtype)
        img2 = Image.load_file(f'{path}/BRATS2021/training/BraTS2021_00597/BraTS2021_00597_t1.nii.gz', dtype=img_dtype)
        fixed = BatchedImages([img1, ])
        moving = BatchedImages([img2,])
        transform = 0

        image_mem = get_gpu_memory(clear=True)
        print(f"Memory for loading images {img_dtype}: {image_mem - start_mem} MB")
        start_mem = image_mem

        transform = AffineRegistration([8, 4, 2, 1], [200, 100, 50, 20], fixed, moving, \
            dtype=img_dtype,
            loss_type='cc', optimizer='Adam', optimizer_lr=3e-4) #, optimizer_params={'momentum': 0.9})
        transform.optimize()
        # get memory after affine registration
        aff_mem = get_gpu_memory(clear=True)

        print(f"Memory for affine registration {img_dtype}: {aff_mem - start_mem} MB")
        init_affine = transform.get_affine_matrix().detach()
        del transform

        start_mem = get_gpu_memory(clear=True)
        reg = SyNRegistration(scales=[4, 2, 1], iterations=[100, 50, 20], fixed_images=fixed, moving_images=moving, dtype=img_dtype,
                                    optimizer='Adam', optimizer_lr=0.2, init_affine=init_affine)
        a = time()
        reg.optimize()
        print(time() - a)
        end = get_gpu_memory(clear=True)
        print(f"Memory used for {img_dtype}: {end - start_mem} MB\n")
        del reg
        del fixed
        del moving
        del img1
        del img2
